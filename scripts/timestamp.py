import traceback

import numpy as np
import cv2


class TimestampManager:
    def __init__(self, video_path, npy_path):
        self.video_path = video_path
        self.fps = 0.0
        self.total_frames = 0
        self.timestamps = None
        self.start_unix_time = 0.0

        self._get_video_info()
        if npy_path:
            self.load_npy(npy_path)

    def _get_video_info(self):
        cap = cv2.VideoCapture(self.video_path)
        self.fps = cap.get(cv2.CAP_PROP_FPS)
        self.total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        cap.release()

    def load_npy(self, path, is_competition_split: bool = False):
        data = np.load(path).astype(np.double)
        if not is_competition_split:
            self.timestamps = np.array([int(xx / 1e9) + (xx / 1e9) % 1 for xx in data]) + 28800.0
        self.start_unix_time = self.timestamps[0]

    def unix_to_relative_secs(self, unix_ts):
        return unix_ts - self.start_unix_time

    def unix_to_frame(self, unix_ts):
        idx = (np.abs(self.timestamps - unix_ts)).argmin()
        return idx

    def frame_to_unix(self, frame_idx):
        return self.timestamps[min(frame_idx, len(self.timestamps) - 1)]

    def get_action_duration(self, start_unix, end_unix):
        return end_unix - start_unix


if __name__ == "__main__":
    def get_video_info(video_path: str) -> dict:
        try:
            cap = cv2.VideoCapture(video_path)
            total_frames = cap.get(cv2.CAP_PROP_FRAME_COUNT)
            fps = cap.get(cv2.CAP_PROP_FPS)
            duration = total_frames / fps
            return {
                "path": video_path,
                "length": total_frames,
                "fps": fps,
                "duration": duration
            }
        except Exception as e:
            print(e)
            print(traceback.format_exc())

    tsm = TimestampManager("../demo/long_range_videos/0000.mp4", npy_path="../demo/long_range_videos/0000_timestamps.npy")
    print(len(tsm.timestamps))
    print((tsm.timestamps - tsm.start_unix_time)[:45])
    print(tsm.timestamps - tsm.start_unix_time)
    print(1706159796.525525 - tsm.frame_to_unix(316)) # 1706159796.525525
    print(tsm.unix_to_relative_secs(1706159796.525525))
    print(tsm.unix_to_frame(1706159796.525525))
    print(tsm.frame_to_unix(315))
    print(get_video_info("../demo/long_range_videos/0000.mp4"))