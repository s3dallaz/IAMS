"""Read a few frames without invoking attendance or recognition services."""

import time

import config
from src.computer_vision.camera_manager import CameraManager


def main() -> None:
    camera = CameraManager(
        camera_index=0,
        width=config.CAMERA_WIDTH,
        height=config.CAMERA_HEIGHT,
        background_reader=True,
    )
    try:
        print(f"requested={config.CAMERA_WIDTH}x{config.CAMERA_HEIGHT} fps=30")
        print(f"open={camera.open()}")
        print(f"dimensions={camera.get_frame_dimensions()}")
        count = 0
        started = time.perf_counter()
        for _ in range(5):
            ok, frame = camera.read_frame()
            if ok and frame is not None:
                count += 1
                print(f"frame_{count}_shape={frame.shape}")
            else:
                print("frame_read_failed")
        elapsed = time.perf_counter() - started
        print(f"frames_read={count} elapsed_seconds={elapsed:.3f}")
    finally:
        camera.release()


if __name__ == "__main__":
    main()
