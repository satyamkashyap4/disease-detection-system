import json
import threading
from collections import deque

try:
    import paho.mqtt.client as mqtt
except ImportError:
    mqtt = None


class MQTTWearableClient:
    def __init__(self):
        self._client = None
        self._messages = deque(maxlen=1000)
        self._lock = threading.Lock()
        self.connected = False
        self._topic = ""

    @property
    def available(self) -> bool:
        return mqtt is not None

    def connect(self, host: str, port: int, topic: str, client_id: str = "health-assistant"):
        if mqtt is None:
            raise RuntimeError("paho-mqtt is not installed.")

        self._client = mqtt.Client(client_id=client_id)
        self._client.on_connect = self._on_connect
        self._client.on_message = self._on_message
        self._topic = topic
        self._client.connect(host, int(port), 60)
        self._client.loop_start()

    def disconnect(self):
        if self._client is not None:
            self._client.loop_stop()
            self._client.disconnect()
        self.connected = False

    def pull_messages(self):
        with self._lock:
            messages = list(self._messages)
            self._messages.clear()
        return messages

    def _on_connect(self, client, userdata, flags, rc):
        self.connected = rc == 0
        if self.connected:
            client.subscribe(self._topic)

    def _on_message(self, client, userdata, msg):
        payload = msg.payload.decode("utf-8", errors="ignore")
        try:
            parsed = json.loads(payload)
        except json.JSONDecodeError:
            return
        if isinstance(parsed, dict):
            with self._lock:
                self._messages.append(parsed)
