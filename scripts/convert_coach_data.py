import json
import traceback

import cv2

from timestamp import TimestampManager
from pathlib import Path

def long_range_single_convert(
        video_path: str,
        timestamp_path: str,
        feedbacks: list[str],
        feedback_timestamps: list[float],
        task_type: str,
        source: str,
        question:list[dict]
) -> dict:
    raw_data = {
        "video_name": video_path.split("/")[-1],
        "video_path": video_path,
        "task_type": task_type,
        "source": source,
        "question": question,
        "response": []
    }
    ts = TimestampManager(video_path, timestamp_path)
    for feedback_ts in feedback_timestamps:
        response = {}
        frame = ts.unix_to_frame(feedback_ts)
        response["content"] = feedbacks[frame]
        response["st_time"] = ts.unix_to_relative_secs(feedback_ts)
        end_frame = ts.unix_to_frame(feedback_ts)
        while response["content"] == feedbacks[end_frame]:
            end_frame += 1
        response["end_time"] = ts.unix_to_relative_secs(ts.frame_to_unix(end_frame - 1))
        response["time"] = ""
        raw_data["response"].append(response)
    return raw_data

def convert_long_range_feedback(feedback_file):
    raw_data = []
    if Path(feedback_file).exists():
        try:
            with open(feedback_file, "r") as f:
                data = json.load(f)
                for single_data in data:
                    video_path = single_data["long_range_video_file"]
                    video_path = str((Path(feedback_file).parent / video_path).resolve())
                    ts_file = single_data["video_timestamps"]
                    ts_file = str((Path(feedback_file).parent / ts_file).resolve())
                    feedbacks = single_data["feedbacks"]
                    feedback_timestamps = single_data["feedback_timestamps"]
                    question = [
                        {
                            "content": "I am currently performing exercise. "
                                       "Please monitor my form in real-time, "
                                       "and give me some guidance and feedback.",
                            "time": "1"
                        }
                    ]
                    if Path(video_path).exists() and Path(ts_file).exists():
                        raw_data.append(long_range_single_convert(
                            video_path,
                            ts_file,
                            feedbacks,
                            feedback_timestamps,
                            "QA",
                            "custom",
                            question
                        ))
        except Exception as e:
            print(e)
            print(traceback.format_exc())
    return raw_data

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

def short_clips_single_convert(
        video_path: str,
        feedbacks: list[str],
        task_type: str,
        source: str,
        question: list[dict]
) -> dict:
    feedback_content = ""
    if len(feedbacks) > 0:
        feedback_content = feedbacks[0]
        for s in feedbacks[1:]:
            feedback_content += f" {s}"
    duration = int(get_video_info(video_path)["duration"])
    return {
        "video_name": video_path.split("/")[-1],
        "video_path": video_path,
        "task_type": task_type,
        "source": source,
        "question": question,
        "response": [
            {
                "content": feedback_content,
                "st_time": duration - 1,
                "end_time": duration,
                "time": ""
            }
        ]
    }

def convert_short_clips_feedback(feedback_file):
    raw_data = []
    if Path(feedback_file).exists():
        try:
            with open(feedback_file, "r") as f:
                data = json.load(f)
                for single_data in data:
                    video_path = single_data["video_path"]
                    video_path = str((Path(feedback_file).parent / video_path).resolve())
                    question = [
                        {
                            "content": "I am currently performing exercise. "
                                       "There might be some mistakes in my exercise."
                                       "Please observe my exercise posture carefully, "
                                       "and give me some feedback and suggestions.",
                            "time": "1"
                        }
                    ]
                    if Path(video_path).exists():
                        raw_data.append(short_clips_single_convert(
                            video_path,
                            single_data["feedbacks"],
                            "QA",
                            "custom",
                            question
                        ))
        except Exception as e:
            print(e)
            print(traceback.format_exc())
    return raw_data

def fine_grained_single_convert(
        video_path: str,
        labels_descriptive: list[str],
        task_type: str,
        source: str,
        question: list[dict]
):
    labels = [{"exercise_name": s[0], "feedback": s[1]} for s in [l.split(" - ") for l in labels_descriptive]]
    duration = int(get_video_info(video_path)["duration"])
    feedback_content = ""
    exercise_name = ""
    counter = 1
    for index, l in enumerate(labels):
        if exercise_name != l["exercise_name"]:
            if feedback_content != "":
                feedback_content = feedback_content[:len(feedback_content) - 1] + "."
            exercise_name = l["exercise_name"]
            counter = 1
            feedback_content += (
                "The user" + ("" if index == 0 else " also")
                + f" performed an exercise called {exercise_name}. "
                "Here are some detailed feedbacks and observations: "
                f"{counter}. {l['feedback']};"
            )
        else:
            counter += 1
            feedback_content += f"{counter}. {l['feedback']};"
    feedback_content = feedback_content[:len(feedback_content) - 1] + "."
    return {
        "video_name": video_path.split("/")[-1],
        "video_path": video_path,
        "task_type": task_type,
        "source": source,
        "question": question,
        "response": [
            {
                "content": feedback_content,
                "st_time": duration - 1,
                "end_time": duration,
                "time": ""
            }
        ]
    }

def convert_fine_grained_feedback(feedback_file):
    raw_data = []
    if Path(feedback_file).exists():
        try:
            with open(feedback_file, "r") as f:
                data = json.load(f)
                for single_data in data:
                    video_path = single_data["video_path"]
                    video_path = str((Path(feedback_file).parent / video_path).resolve())
                    question = [
                        {
                            "content": "The user in the video is doing some exercises. "
                                       "Please observe his/her exercise carefully and tell me what exercises are the user doing. "
                                       "For each exercise, please also list you detailed observations and feedbacks.",
                            "time": "1"
                        }
                    ]
                    if Path(video_path).exists():
                        raw_data.append(fine_grained_single_convert(
                            video_path,
                            single_data["labels_descriptive"],
                            "QA",
                            "custom",
                            question
                        ))
        except Exception as e:
            print(e)
            print(traceback.format_exc())
    return raw_data

def question_single_convert(
        video_path: str,
        query: list[str],
        response: list[str],
        task_type: str,
        source: str,
) -> list[dict]:
    raw_data = []
    duration = int(get_video_info(video_path)["duration"])
    for index, q in enumerate(query):
        raw_data.append({
            "video_name": video_path.split("/")[-1],
            "video_path": video_path,
            "task_type": task_type,
            "source": source,
            "question": [
                {
                    "content": q,
                    "time": "1"
                }
            ],
            "response": [
                {
                    "content": response[index],
                    "st_time": duration - 1,
                    "end_time": duration,
                    "time": ""
                }
            ]
        })
    return raw_data

def convert_questions(question_file: str):
    raw_data = []
    if Path(question_file).exists():
        try:
            with open(question_file, "r") as f:
                data = json.load(f)
                for single_data in data:
                    video_path = single_data["video_path"]
                    video_path = str((Path(question_file).parent / video_path).resolve())
                    if Path(video_path).exists():
                        raw_data += question_single_convert(
                            video_path,
                            single_data["fine_grain"]["query"] + single_data["high_level"]["query"],
                            single_data["fine_grain"]["response"] + single_data["high_level"]["response"],
                            "QA",
                            "custom",
                        )
        except Exception as e:
            print(e)
            print(traceback.format_exc())
    return raw_data


def save_json(data: list[dict], path: str):
    try:
        with open(path, "w") as f:
            json.dump(data, f, ident=4)
    except Exception as e:
        print(e)
        print(traceback.format_exc())


if __name__ == "__main__":
    raw_data = convert_long_range_feedback("../demo/feedbacks_long_range.json")
    print(json.dumps(raw_data,indent=4))
