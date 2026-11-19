#ifndef __PRB_CONTROL_HH__
#define __PRB_CONTROL_HH__

#include <array>
#include <cstdint>
#include <vector>

#include "mem/cache/cache_probe_arg.hh"
#include "mem/cache/tags/partitioning_policies/base_pp.hh"
#include "mem/cache/tags/partitioning_policies/partition_manager.hh"
#include "mem/port.hh"
#include "params/PrbPartitionManager.hh"
#include "params/PrbTelemetry.hh"
#include "params/PrbTraffic.hh"
#include "params/PrbWayPolicy.hh"
#include "sim/clocked_object.hh"
#include "sim/eventq.hh"
#include "sim/probe/probe.hh"

namespace gem5
{
class BaseCache;

namespace prb
{

class StreamPartitionManager : public partitioning_policy::PartitionManager
{
  public:
    explicit StreamPartitionManager(const PrbPartitionManagerParams &p);
    uint64_t readPacketPartitionID(PacketPtr pkt) const override;
};

class WayPolicy : public partitioning_policy::BasePartitioningPolicy
{
  public:
    explicit WayPolicy(const PrbWayPolicyParams &p);
    void configure(unsigned foreground_ways);
    std::vector<uint64_t> readback() const;
    void filterByPartition(std::vector<ReplaceableEntry *> &entries,
                           const uint64_t partition_id) const override;
    void notifyAcquire(uint64_t partition_id) override {}
    void notifyRelease(uint64_t partition_id) override {}

  private:
    const unsigned associativity;
    std::array<uint64_t, 2> mask{};
    mutable std::array<uint64_t, 2> victim_searches{};
};

class Telemetry : public SimObject
{
  public:
    explicit Telemetry(const PrbTelemetryParams &p);
    void regProbeListeners() override;
    std::vector<uint64_t> readCounters() const;

  private:
    using Listener = ProbeListenerArgFunc<CacheAccessProbeArg>;
    void observe(const CacheAccessProbeArg &access, bool hit);
    BaseCache &cache;
    ProbeListenerPtr<Listener> hit_listener;
    ProbeListenerPtr<Listener> miss_listener;
    std::array<uint64_t, 2> hits{};
    std::array<uint64_t, 2> misses{};
};

class Traffic : public ClockedObject
{
  public:
    explicit Traffic(const PrbTrafficParams &p);
    Port &getPort(const std::string &name, PortID id=InvalidPortID) override;
    void init() override;
    void setPattern(uint64_t lines, uint64_t stride, Tick period);
    void markPhase();
    void setLimit(unsigned limit);
    std::vector<uint64_t> progress() const;

  private:
    class TimingPort : public RequestPort
    {
      public:
        explicit TimingPort(Traffic &traffic);
        bool recvTimingResp(PacketPtr response) override;
        void recvReqRetry() override;
      private:
        Traffic &traffic;
    };

    struct Flight : public Packet::SenderState
    {
        Flight(uint64_t epoch, Tick issued) : epoch(epoch), issued(issued) {}
        const uint64_t epoch;
        const Tick issued;
    };

    void send();
    void scheduleSend(Tick at);
    bool response(PacketPtr packet);
    void retry();

    TimingPort port;
    const Addr base;
    const uint32_t stream;
    const RequestorID requestor;
    EventFunctionWrapper send_event;
    PacketPtr waiting = nullptr;
    unsigned inflight = 0;
    unsigned limit = 8;
    uint64_t epoch = 0;
    uint64_t lines = 0;
    uint64_t stride = 1;
    uint64_t cursor = 0;
    Tick period = 1;
    Tick next_issue = 0;
    uint64_t completed = 0;
    uint64_t phase_completed = 0;
    uint64_t phase_latency = 0;
};

} // namespace prb
} // namespace gem5

#endif
