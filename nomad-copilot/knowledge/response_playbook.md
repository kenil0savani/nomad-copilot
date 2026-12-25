# What to do next

## Response for likely attacks (high risk)
Isolate the device from the rest of the network, for example by moving it to a separate VLAN or
blocking its traffic at the router. Check whether Telnet (ports 23 and 2323) is open, change the
default password, update the firmware and reboot it. Look for the target addresses of the flood and
block them if needed. Keep a short packet capture as evidence.

## Response for unsure or low risk alerts
Do not isolate the device yet. Watch the device for the next minutes and compare with its normal
behaviour. Take a short packet capture to check the destinations and ports. If the same device
creates many weak alerts after a known change, retrain or recalibrate the detector for it.
