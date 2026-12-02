from bruhos.brain.adapters.rules import RulesPlanner
from bruhos.runtime import Runtime
from bruhos.sim.kinematic import SimBody
from bruhos.trace import LocalSink, SinkDispatcher


def test_sink_dispatcher_flush_succeeds_after_close(tmp_path):
    ep = Runtime(SimBody(), RulesPlanner()).run("Wave hello.")
    dispatcher = SinkDispatcher([LocalSink(tmp_path)])
    dispatcher.submit(ep)
    dispatcher.close()
    assert dispatcher.flush(timeout=2.0) is True
    assert len(dispatcher.receipts) == 1
    assert dispatcher.receipts[0][0] == ep.episode_id
    assert dispatcher.receipts[0][1] == "local"
