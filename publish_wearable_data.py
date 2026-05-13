import argparse
import json
import random
import time
from datetime import datetime

import paho.mqtt.client as mqtt


def generate_payload():
    heart_rate = max(45, min(165, int(random.gauss(80, 12))))
    spo2 = round(max(85.0, min(100.0, random.gauss(97.0, 1.2))), 2)
    glucose = round(max(65.0, min(250.0, random.gauss(115.0, 20.0))), 2)
    return {
        "heart_rate": heart_rate,
        "spo2": spo2,
        "glucose": glucose,
        "timestamp": datetime.utcnow().strftime("%H:%M:%S"),
    }


def main():
    parser = argparse.ArgumentParser(description="Publish sample wearable vitals to MQTT.")
    parser.add_argument("--host", default="localhost", help="MQTT broker host")
    parser.add_argument("--port", type=int, default=1883, help="MQTT broker port")
    parser.add_argument("--topic", default="health/wearable/vitals", help="MQTT topic")
    parser.add_argument("--interval", type=float, default=1.0, help="Seconds between messages")
    parser.add_argument("--count", type=int, default=0, help="Messages to send (0 = infinite)")
    args = parser.parse_args()

    client = mqtt.Client(client_id=f"wearable-publisher-{random.randint(1000, 9999)}")
    client.connect(args.host, args.port, 60)
    client.loop_start()

    sent = 0
    print(
        f"Publishing to mqtt://{args.host}:{args.port} topic='{args.topic}' "
        f"every {args.interval}s (count={args.count or 'infinite'})"
    )
    try:
        while True:
            payload = generate_payload()
            client.publish(args.topic, json.dumps(payload))
            sent += 1
            print(f"[{sent}] {payload}")
            if args.count > 0 and sent >= args.count:
                break
            time.sleep(args.interval)
    except KeyboardInterrupt:
        print("Stopped by user.")
    finally:
        client.loop_stop()
        client.disconnect()


if __name__ == "__main__":
    main()
