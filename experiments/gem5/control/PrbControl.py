from m5.SimObject import PyBindMethod, SimObject
from m5.objects.ClockedObject import ClockedObject
from m5.objects.PartitioningPolicies import BasePartitioningPolicy, PartitionManager
from m5.params import Param, RequestPort
from m5.proxy import Parent


class PrbPartitionManager(PartitionManager):
    type = "PrbPartitionManager"
    cxx_header = "prb_control/control.hh"
    cxx_class = "gem5::prb::StreamPartitionManager"


class PrbWayPolicy(BasePartitioningPolicy):
    type = "PrbWayPolicy"
    cxx_header = "prb_control/control.hh"
    cxx_class = "gem5::prb::WayPolicy"
    associativity = Param.Unsigned(8, "Associativity of the attached cache")
    cxx_exports = [PyBindMethod(name) for name in ("configure", "readback")]


class PrbTelemetry(SimObject):
    type = "PrbTelemetry"
    cxx_header = "prb_control/control.hh"
    cxx_class = "gem5::prb::Telemetry"
    cache = Param.BaseCache("Cache that emits demand hit and miss probes")
    cxx_exports = [PyBindMethod("readCounters")]


class PrbTraffic(ClockedObject):
    type = "PrbTraffic"
    cxx_header = "prb_control/control.hh"
    cxx_class = "gem5::prb::Traffic"
    system = Param.System(Parent.any, "System for requestor registration")
    stream_id = Param.Unsigned("Tag for the memory request stream")
    base_addr = Param.Addr("Base address for the stream")
    port = RequestPort("Timing request port")
    cxx_exports = [PyBindMethod(name) for name in ("setPattern", "markPhase", "setLimit", "progress")]
