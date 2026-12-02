"""Check bounded collection, message order, controls and no-active-decode delay."""
import unittest
from lc_ingress100 import collect
class Socket:
 def __init__(self,arrivals):self.now=0.;self.arrivals=list(arrivals);self.polls=0
 def clock(self):return self.now
 def poll(self,ms):
  self.polls+=1;end=self.now+ms/1000
  if self.arrivals and self.arrivals[0][0]<=end:
   self.now=max(self.now,self.arrivals[0][0]);return True
  self.now=end;return False
 def receive(self):return self.arrivals.pop(0)[1]
 def run(self,initial,**extra):return collect(initial,active=False,is_generate=lambda v:isinstance(v,int),poll=self.poll,receive=self.receive,wait_ms=10,limit=-1,clock=self.clock,**extra)
class Checks(unittest.TestCase):
 def test_burst_order(self):
  s=Socket([(i/1000,i) for i in range(1,8)]);out,ms=s.run([0]);self.assertEqual(out,list(range(8)));self.assertLessEqual(ms,11)
 def test_singleton_bounded(self):
  s=Socket([]);out,ms=s.run([0]);self.assertEqual(out,[0]);self.assertLessEqual(ms,11)
 def test_control_not_delayed(self):
  s=Socket([]);out,ms=s.run(['control']);self.assertEqual(ms,0);self.assertEqual(s.polls,0)
 def test_control_stops_collection(self):
  s=Socket([(0.001,'control'),(0.002,2)]);out,ms=s.run([0]);self.assertEqual(out,[0,'control']);self.assertEqual(len(s.arrivals),1)
 def test_other_rank_none(self):
  s=Socket([]);out,ms=s.run(None);self.assertIsNone(out);self.assertEqual(s.polls,0)
 def test_native_receive_limit(self):
  s=Socket([(i/1000,i) for i in range(1,8)]);out,ms=collect([0],active=False,is_generate=lambda v:isinstance(v,int),poll=s.poll,receive=s.receive,wait_ms=10,limit=3,clock=s.clock);self.assertEqual(out,[0,1,2])
 def test_active_decode_no_delay(self):
  s=Socket([]);out,ms=collect([0],active=True,is_generate=lambda v:True,poll=s.poll,receive=s.receive,wait_ms=10,limit=-1,clock=s.clock);self.assertEqual(ms,0);self.assertEqual(s.polls,0)
 def test_early_flush_at_cap(self):
  s=Socket([(i/1000,i) for i in range(1,8)]);out,ms=collect([0],active=False,is_generate=lambda v:True,poll=s.poll,receive=s.receive,wait_ms=100,limit=-1,clock=s.clock,target=8);self.assertEqual(out,list(range(8)));self.assertLess(ms,10)
 def test_slower_burst_fully_collected(self):
  s=Socket([(i/100,i) for i in range(1,8)]);out,ms=collect([0],active=False,is_generate=lambda v:True,poll=s.poll,receive=s.receive,wait_ms=100,limit=-1,clock=s.clock,target=8);self.assertEqual(out,list(range(8)));self.assertLessEqual(ms,71)
if __name__=='__main__':unittest.main()
