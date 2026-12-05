import unittest,xml.etree.ElementTree as ET
from pathlib import Path
class T(unittest.TestCase):
 def test_physical_ramp_exists(self):
  root=ET.parse(Path(__file__).resolve().parents[1]/'models'/'steadybot_two_link_wheel_legs.xml').getroot();g=root.find(".//geom[@name='jump_ramp']")
  self.assertIsNotNone(g);self.assertEqual(g.get('type'),'box');self.assertEqual(g.get('euler'),'0 -8 0');self.assertNotEqual(g.get('contype'),'0')
 def test_no_noslip_solver_cheat(self):
  text=(Path(__file__).resolve().parents[1]/'models'/'steadybot_two_link_wheel_legs.xml').read_text().lower();self.assertNotIn('noslip',text)
if __name__=='__main__':unittest.main()
