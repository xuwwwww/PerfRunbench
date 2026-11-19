#include "prb_control/control.hh"

#include <algorithm>
#include <memory>
#include <numeric>

#include "base/logging.hh"
#include "mem/cache/base.hh"
#include "mem/cache/replacement_policies/replaceable_entry.hh"
#include "sim/cur_tick.hh"
#include "sim/system.hh"

namespace gem5::prb
{

StreamPartitionManager::StreamPartitionManager(
    const PrbPartitionManagerParams &p) : PartitionManager(p)
{
}

uint64_t
StreamPartitionManager::readPacketPartitionID(PacketPtr packet) const
{
    return packet->req->hasStreamId() ? packet->req->streamId() : 2;
}

WayPolicy::WayPolicy(const PrbWayPolicyParams &p)
    : BasePartitioningPolicy(p), associativity(p.associativity)
{
    fatal_if(associativity < 2 || associativity > 63,
             "PRB requires 2 to 63 associative ways");
    configure(0);
}

void
WayPolicy::configure(unsigned foreground_ways)
{
    fatal_if(foreground_ways >= associativity, "Invalid foreground way count");
    const uint64_t all = (uint64_t{1} << associativity) - 1;
    mask[0] = foreground_ways ? (uint64_t{1} << foreground_ways) - 1 : all;
    mask[1] = foreground_ways ? all ^ mask[0] : all;
}

std::vector<uint64_t>
WayPolicy::readback() const
{
    return {mask[0], mask[1], victim_searches[0], victim_searches[1]};
}

void
WayPolicy::filterByPartition(std::vector<ReplaceableEntry *> &entries,
                             const uint64_t partition_id) const
{
    if (partition_id >= mask.size())
        return;
    ++victim_searches[partition_id];
    const uint64_t allowed = mask[partition_id];
    entries.erase(std::remove_if(entries.begin(), entries.end(),
        [allowed](const ReplaceableEntry *entry) {
            return (allowed & (uint64_t{1} << entry->getWay())) == 0;
        }), entries.end());
}

Telemetry::Telemetry(const PrbTelemetryParams &p)
    : SimObject(p), cache(*p.cache)
{
}

void
Telemetry::regProbeListeners()
{
    hit_listener = cache.getProbeManager()->connect<Listener>(
        "Hit", [this](const auto &access) { observe(access, true); });
    miss_listener = cache.getProbeManager()->connect<Listener>(
        "Miss", [this](const auto &access) { observe(access, false); });
}

void
Telemetry::observe(const CacheAccessProbeArg &access, bool hit)
{
    const auto &request = access.pkt->req;
    if (!request->hasStreamId() || request->streamId() >= hits.size())
        return;
    auto &counter = hit ? hits : misses;
    ++counter[request->streamId()];
}

std::vector<uint64_t>
Telemetry::readCounters() const
{
    return {hits[0], misses[0], hits[1], misses[1]};
}

Traffic::TimingPort::TimingPort(Traffic &traffic)
    : RequestPort(traffic.name() + ".port"), traffic(traffic)
{
}

bool
Traffic::TimingPort::recvTimingResp(PacketPtr packet)
{
    return traffic.response(packet);
}

void
Traffic::TimingPort::recvReqRetry()
{
    traffic.retry();
}

Traffic::Traffic(const PrbTrafficParams &p)
    : ClockedObject(p), port(*this), base(p.base_addr), stream(p.stream_id),
      requestor(p.system->getRequestorId(this)),
      send_event([this]{ send(); }, name())
{
    fatal_if(stream > 1 || base % 64, "Invalid memory stream or base address");
}

Port &
Traffic::getPort(const std::string &if_name, PortID id)
{
    return if_name == "port" ? port : ClockedObject::getPort(if_name, id);
}

void
Traffic::init()
{
    ClockedObject::init();
    fatal_if(!port.isConnected(), "PRB traffic port is disconnected");
}

void
Traffic::setPattern(uint64_t active_lines, uint64_t line_stride, Tick gap)
{
    fatal_if((active_lines && std::gcd(active_lines, line_stride) != 1) ||
             gap == 0, "Invalid PRB read pattern");
    lines = active_lines;
    stride = line_stride;
    period = gap;
    cursor = 0;
    markPhase();
    if (send_event.scheduled())
        deschedule(send_event);
    scheduleSend(curTick() + period);
}

void
Traffic::markPhase()
{
    ++epoch;
    phase_completed = 0;
    phase_latency = 0;
}

void
Traffic::setLimit(unsigned value)
{
    fatal_if(value == 0 || value > 32, "Invalid PRB in-flight limit");
    limit = value;
    scheduleSend(std::max(curTick() + 1, next_issue));
}

std::vector<uint64_t>
Traffic::progress() const
{
    return {completed, phase_completed, phase_latency, inflight, limit};
}

void
Traffic::scheduleSend(Tick when)
{
    if (lines && !waiting && inflight < limit && !send_event.scheduled())
        schedule(send_event, when);
}

void
Traffic::send()
{
    if (waiting || !lines || inflight >= limit)
        return;
    auto request = std::make_shared<Request>(
        base + 64 * cursor, 64, 0, requestor);
    request->setStreamId(stream);
    cursor = (cursor + stride) % lines;
    auto *packet = new Packet(request, MemCmd::ReadReq);
    packet->allocate();
    packet->pushSenderState(new Flight(epoch, curTick()));
    if (port.sendTimingReq(packet)) {
        ++inflight;
        next_issue = curTick() + period;
        scheduleSend(next_issue);
    } else {
        waiting = packet;
    }
}

bool
Traffic::response(PacketPtr packet)
{
    auto *flight = static_cast<Flight *>(packet->popSenderState());
    fatal_if(!flight || inflight == 0, "PRB response without a live request");
    --inflight;
    ++completed;
    if (flight->epoch == epoch) {
        ++phase_completed;
        phase_latency += curTick() - flight->issued;
    }
    delete flight;
    delete packet;
    scheduleSend(std::max(curTick() + 1, next_issue));
    return true;
}

void
Traffic::retry()
{
    fatal_if(!waiting, "PRB retry without a pending request");
    if (port.sendTimingReq(waiting)) {
        waiting = nullptr;
        ++inflight;
        next_issue = curTick() + period;
        scheduleSend(next_issue);
    }
}

} // namespace gem5::prb
