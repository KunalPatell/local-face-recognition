"""
Test dynamic seat map path resolution.
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))
from src.live_camera import _make_chair_monitor

m201 = _make_chair_monitor("201")
print("Channel 201 seat_map_path:", m201.seats[0]["bbox"] if m201 and m201.seats else "No seats loaded")

m601 = _make_chair_monitor("601")
print("Channel 601 use_seat_map:", m601.use_seat_map if m601 else "None")
