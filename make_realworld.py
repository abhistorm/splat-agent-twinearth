"""Build a real-world 2D/3D twin for any place.

Usage:
  python make_realworld.py --lat 23.2886 --lon 77.2757 --name "TwinEarth example site"
"""
import argparse
import json

from splat_agent.realworld import build_realworld_twin

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--lat", type=float, required=True)
    parser.add_argument("--lon", type=float, required=True)
    parser.add_argument("--name", default="Real-world twin")
    parser.add_argument("--out", default="results/realworld")
    parser.add_argument("--zoom", type=int, default=17)
    args = parser.parse_args()
    summary = build_realworld_twin(args.lat, args.lon, args.name, args.out,
                                   zoom=args.zoom)
    print(json.dumps(summary, indent=2))
