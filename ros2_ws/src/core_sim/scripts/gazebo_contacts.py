"""Optional Gazebo contact observation for a dedicated, instrumented WP03 run."""

from collections import Counter
from threading import Lock
import xml.etree.ElementTree as ET


# The spawn launcher instruments every collision of the stock Waffle, plus its cover.
WAFFLE_CONTACTS = {
    'base_link/base_collision', 'base_link/lidar_height_cover',
    'base_scan/lidar_sensor_collision', 'wheel_left_link/wheel_left_collision',
    'wheel_right_link/wheel_right_collision', 'caster_back_left_link/collision',
    'caster_back_right_link/collision', 'camera_link/collision',
}


class GazeboContacts:
    def __init__(self, names, world):
        from gz.msgs.contacts_pb2 import Contacts
        from gz.transport import Node

        self.node = Node()
        self.lock = Lock()
        self.contacts = Counter()
        topics = [name for name in self.node.topic_list()
                  if name.endswith('/contacts') or '/contacts/' in name]
        self.topics = [name for name in topics if self.node.subscribe(Contacts, name, self.observe)]
        dock_topics = {sensor.text for sensor in ET.parse(world).findall('.//sensor/contact/topic')
                       if sensor.text.startswith('/csa/docks/')}
        robot_topics = {f'/{name}/contacts/{geometry}' for name in names for geometry in WAFFLE_CONTACTS}
        missing = (dock_topics | robot_topics) - set(self.topics)
        self.covered = bool(dock_topics) and not missing
        if not self.covered:
            self.close()
            raise RuntimeError(f'Incomplete Gazebo contact coverage: {sorted(missing)}')

    def observe(self, message):
        for contact in message.contact:
            pair = tuple(sorted((contact.collision1.name, contact.collision2.name)))
            if not any('factory_ground' in name for name in pair):
                with self.lock:
                    self.contacts[pair] += 1

    def close(self):
        for topic in self.topics:
            self.node.unsubscribe(topic)
        self.topics.clear()

    @staticmethod
    def _floor_marker(pair):
        return any(name.startswith('home_zone_') for name in pair)

    def report(self):
        with self.lock:
            pairs = [{'entities': pair, 'records': count} for pair, count in sorted(self.contacts.items())]
            return {'physical_contacts_measured': self.covered,
                    'physical_contact_coverage_verified': self.covered,
                    'physical_contact_count': sum(self.contacts.values()),
                    # Home-zone pads are 2 cm floor markers with a collision shape; goals deliberately sit on them.
                    'floor_marker_contact_count': sum(c for pair, c in self.contacts.items() if self._floor_marker(pair)),
                    'obstacle_contact_count': sum(c for pair, c in self.contacts.items() if not self._floor_marker(pair)),
                    'physical_contact_pairs': pairs,
                    'physical_contact_unit': 'Gazebo non-ground contact records (may repeat across sensors/steps)'}


class GazeboContactsProcess:
    """GazeboContacts with identical coverage, filtering and report fields, run in a separate Python process (P4).

    The 252 contact topics deliver ~46,000 callbacks per simulated second; in the harness process they contend for the GIL
    with the ROS callbacks. Raises RuntimeError('Incomplete Gazebo contact coverage ...') exactly like GazeboContacts.
    """

    def __init__(self, names, world, start_timeout=120.0):
        import json
        import os
        import select
        import subprocess
        import sys
        self._json = json
        script = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'contact_monitor_proc.py')
        self._proc = subprocess.Popen([sys.executable, '-B', script, str(world), *names], stdin=subprocess.PIPE,
                                      stdout=subprocess.PIPE, text=True, bufsize=1)
        self.perf = {}
        ready, _, _ = select.select([self._proc.stdout], [], [], start_timeout)
        line = self._proc.stdout.readline() if ready else ''
        if not line:
            self._kill()
            raise RuntimeError('Incomplete Gazebo contact coverage: contact monitor process did not start')
        reply = json.loads(line)
        if not reply.get('ok'):
            self._proc.wait(timeout=10)
            raise RuntimeError(reply.get('error', 'Incomplete Gazebo contact coverage: monitor failed'))
        self.topics, self.covered = list(reply['topics']), bool(reply['covered'])

    def _kill(self):
        self._proc.kill()
        self._proc.wait(timeout=10)

    def report(self):
        import select
        self._proc.stdin.write('report\n')
        self._proc.stdin.flush()
        ready, _, _ = select.select([self._proc.stdout], [], [], 30.0)
        line = self._proc.stdout.readline() if ready else ''
        if not line:
            raise RuntimeError('Contact monitor process did not answer: contact coverage lost')
        reply = self._json.loads(line)
        self.perf = reply['perf']
        report = reply['report']
        # JSON turns the (tuple) entity pairs into lists; restore the in-process representation.
        for pair in report.get('physical_contact_pairs', []):
            pair['entities'] = tuple(pair['entities'])
        return report

    def close(self):
        try:
            self._proc.stdin.write('close\n')
            self._proc.stdin.flush()
            self._proc.wait(timeout=15)
        except Exception:
            self._kill()
