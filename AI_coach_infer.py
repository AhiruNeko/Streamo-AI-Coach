import argparse
import json
import os
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
from PIL import Image, ImageFont


os.environ.setdefault('MIN_PIXELS', '3136')
os.environ.setdefault('MAX_PIXELS', '100352')


# SYSTEM_PROMPT = """
# You are a helpful assistant specializing in streaming video analysis.
# You will receive input frame by frame, each labeled with absolute time intervals
# in the exact format <Xs-Ys> (e.g., <0s-1s>). Follow these rules precisely:
#
# 1. Use </Silence> when:
#    - No relevant event has started, OR
#    - The current input is irrelevant to the given question.
#
# 2. Use </Standby> when:
#    - An event is in progress but has not yet completed, OR
#    - The current input is relevant but the question cannot yet be answered.
#
# 3. Use </Response> only when:
#    - An event has fully concluded, OR
#    - The available information is sufficient to fully answer the question.
#    Provide a complete description at this point.
#
# Do not provide partial answers or speculate beyond the given information.
# Whenever you deliver an answer, begin with </Response>.
# """.strip()

SYSTEM_PROMPT = """
You are a real-time AI fitness coach. You analyze video frames labeled with time intervals <Xs-Ys> to provide immediate, actionable feedback on the user's exercise form. Follow these rules precisely:

1. Use </Silence> when:
   - The user is not performing any exercise, or the input is purely preparation (e.g., adjusting the camera).

2. Use </Standby> when:
   - The user's form is correct and consistent. No intervention is needed at this moment. Stay observant.

3. Use </Response> when:
   - You detect a specific postural error (e.g., rounded back, shallow depth, improper tempo). 
   - You observe a successful completion of a rep that deserves encouragement.
   - You need to provide a safety warning.
   
Your response must be concise (under 15 words) and directive. For example: "/Response <2s-3s>: Keep your back straight" or "/Response <5s-6s>: Lower your hips more."

Do not wait for the entire set to finish. Provide feedback the moment the visual evidence is sufficient to identify a movement pattern or error.
""".strip()

DEFAULT_CAPTION_QUESTION = 'Detect and summarize each event sequence in the video.'
STATE_SILENCE = '</Silence>'
STATE_STANDBY = '</Standby>'
STATE_RESPONSE = '</Response>'
RESPONSE_PREFIXES = (STATE_RESPONSE, STATE_STANDBY, STATE_SILENCE)
DEFAULT_SUBTITLE_MAX_LINES = 4
SUBTITLE_FONT_CANDIDATES = (
    '/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc',
    '/usr/share/fonts/opentype/noto/NotoSerifCJK-Regular.ttc',
    '/usr/share/fonts/truetype/noto/NotoSansCJK-Regular.ttc',
    '/usr/share/fonts/truetype/noto/NotoSerifCJK-Regular.ttc',
    '/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf',
)


def format_seconds(seconds: float) -> str:
    if abs(seconds - round(seconds)) < 1e-9:
        return str(int(round(seconds)))
    return f'{seconds:.3f}'.rstrip('0').rstrip('.')


def parse_response(response: str) -> Tuple[str, str]:
    for prefix in RESPONSE_PREFIXES:
        if response.startswith(prefix):
            return prefix, response[len(prefix):].lstrip()
    return 'other', response


class VideoFrameExtractor:

    def __init__(self, video_path: str, target_fps: float = 1.0):
        self.video_path = video_path
        self.target_fps = target_fps
        self.cap = cv2.VideoCapture(video_path)
        if not self.cap.isOpened():
            raise ValueError(f'Cannot open video: {video_path}')

        self.original_fps = self.cap.get(cv2.CAP_PROP_FPS)
        self.total_frames = int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if self.original_fps <= 0:
            raise ValueError(f'Invalid FPS for video: {video_path}')
        self.duration = self.total_frames / self.original_fps
        self.num_extracted_frames = max(1, int(self.duration * self.target_fps))

    def get_frame_at_time(self, time_sec: float) -> Image.Image:
        frame_idx = min(int(time_sec * self.original_fps), self.total_frames - 1)
        self.cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
        success, frame = self.cap.read()
        if not success:
            raise ValueError(f'Cannot read frame at time {time_sec}s (frame {frame_idx})')
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        return Image.fromarray(frame_rgb)

    def get_frame_at_round(self, round_num: int) -> Image.Image:
        time_sec = round_num / self.target_fps
        return self.get_frame_at_time(time_sec)

    def get_total_rounds(self) -> int:
        return self.num_extracted_frames

    def close(self) -> None:
        if self.cap is not None:
            self.cap.release()
            self.cap = None

    def __del__(self):
        self.close()


def make_user_content(round_num: int, fps: float, question: str, include_question: bool) -> str:
    start_sec = round_num / fps
    end_sec = (round_num + 1) / fps
    time_tag = f'<{format_seconds(start_sec)}s-{format_seconds(end_sec)}s>\n<image>'
    if include_question:
        return f'{question}\n{time_tag}'
    return time_tag


def build_stream_window(
    *,
    video_extractor: VideoFrameExtractor,
    round_num: int,
    fps: float,
    system: str,
    question: str,
    question_time: int,
    data: Optional[Dict] = None,
    answer: Optional[str] = None,
) -> Dict:
    max_rounds = 120
    frame = video_extractor.get_frame_at_round(round_num)

    if data is None:
        if round_num != 0:
            raise ValueError('round_num must be 0 when data is None')
        messages = [{'role': 'system', 'content': system}]
        include_question = True
        messages.append({
            'role': 'user',
            'content': make_user_content(round_num, fps, question, include_question),
        })
        return {'images': [frame], 'messages': messages}

    messages = data['messages']
    if answer is not None:
        messages.append({'role': 'assistant', 'content': answer})
    include_question = round_num == question_time
    messages.append({
        'role': 'user',
        'content': make_user_content(round_num, fps, question, include_question),
    })
    data['images'].append(frame)

    if len(data['images']) > max_rounds:
        rounds_to_remove = len(data['images']) - max_rounds
        start_round = round_num - max_rounds + 1

        new_messages = messages[:1]
        messages_to_skip = rounds_to_remove * 2
        new_messages.extend(messages[1 + messages_to_skip:])
        include_question_start = True
        new_messages[1] = {
            'role': 'user',
            'content': make_user_content(start_round, fps, question, include_question_start),
        }

        data['messages'] = new_messages
        data['images'] = data['images'][rounds_to_remove:]

    return data


def load_engine(
    *,
    model_path: Optional[str],
    adapter_path: Optional[str],
    backend: str,
):
    window_size = 120
    from swift.llm import BaseArguments, PtEngine

    resolved_model_path = model_path
    adapters = None
    if adapter_path:
        if not resolved_model_path:
            args = BaseArguments.from_pretrained(adapter_path)
            resolved_model_path = args.model
            if not resolved_model_path:
                raise ValueError(f'Failed to resolve base model from adapter args.json: {adapter_path}')
        adapters = [adapter_path]

    if not resolved_model_path:
        raise ValueError('Either --model-path or --adapter-path must be provided.')

    if backend == 'pt':
        return PtEngine(resolved_model_path, adapters=adapters, max_batch_size=1), resolved_model_path

    if backend == 'vllm':
        from swift.llm import VllmEngine
        return VllmEngine(
            resolved_model_path,
            adapters=adapters,
            max_model_len=32768,
            limit_mm_per_prompt={'image': max(window_size, 16)},
            tensor_parallel_size=1,
            enable_prefix_caching=True,
        ), resolved_model_path

    raise ValueError(f'Unsupported backend: {backend}')


def run_single_infer(engine, infer_request):
    from swift.llm import RequestConfig

    request_config = RequestConfig(max_tokens=512, temperature=0.0)
    resp_list = engine.infer([infer_request], request_config)
    return resp_list[0].choices[0].message.content


def ensure_parent_dir(path: Optional[str]) -> Optional[Path]:
    if not path:
        return None
    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    return output_path


def build_round_record(
    *,
    round_num: int,
    start_sec: float,
    end_sec: float,
    start_st: float,
    end_st: float,
    response: str,
    response_type: str,
    response_body: str,
    is_new_event: bool,
) -> Dict:
    return {
        'round': round_num,
        'start_sec': start_sec,
        'end_sec': end_sec,
        'start_st': start_st,
        'end_st': end_st,
        'response': response,
        'response_type': response_type,
        'response_body': response_body,
        'is_new_event': is_new_event,
    }


def load_subtitle_font(font_path: Optional[str], font_size: int):
    candidates: List[str] = []
    if font_path:
        candidates.append(font_path)
    candidates.extend(SUBTITLE_FONT_CANDIDATES)
    for candidate in candidates:
        if not candidate or not Path(candidate).exists():
            continue
        try:
            return ImageFont.truetype(candidate, font_size)
        except OSError:
            continue
    return ImageFont.load_default()


def parse_args():
    parser = argparse.ArgumentParser(description='Streaming AI coach for Streamo checkpoints.')
    parser.add_argument('--model-path', default=None, help='Full checkpoint / merged model path.')
    parser.add_argument('--adapter-path', default=None, help='Optional LoRA adapter checkpoint path.')
    parser.add_argument('--backend', choices=['pt', 'vllm'], default='pt', help='Inference backend.')
    parser.add_argument('--video-folder', required=True, help='Input video folder.')
    parser.add_argument('--mode', choices=['caption', 'qa'], default='caption', help='Prompting mode.')
    parser.add_argument('--question', default=None, help='Question text. Required for --mode qa.')
    parser.add_argument('--fps', type=float, default=1.0, help='Sampling FPS for streaming inference.')
    parser.add_argument('--save-json', default=None, help='Optional JSON output path for round-level records.')
    args = parser.parse_args()
    if args.fps <= 0:
        parser.error('--fps must be > 0.')
    if args.mode == 'qa' and not args.question:
        parser.error('--question is required when --mode qa.')
    if not args.model_path and not args.adapter_path:
        parser.error('Either --model-path or --adapter-path must be provided.')
    return args


def second2timestamp(target_sec, ts_array):
    t_start = ts_array[0]
    target_ns = t_start + (target_sec * 1e9)
    idx = np.abs(ts_array - target_ns).argmin()

    return ts_array[idx]


def format_st(raw_timestamp):
    seconds = float(raw_timestamp) / 1e9
    return round(seconds, 6)


def single_infer(video_path, timestamps_path, args, engine, resolved_model_path):
    round_records: List[Dict] = []
    question = args.question or DEFAULT_CAPTION_QUESTION
    try:
        video_extractor = VideoFrameExtractor(video_path, target_fps=args.fps)

        total_rounds = video_extractor.get_total_rounds()

        print(f'backend: {args.backend}')
        print(f'model: {resolved_model_path}')
        if args.adapter_path:
            print(f'adapter: {args.adapter_path}')
        print(f'video: {video_path}')
        print(f'timestamps: {timestamps_path}')
        print(f'mode: {args.mode}')
        print(f'question: {question}')
        print(f'fps: {args.fps}')
        print(f'total_rounds: {total_rounds}')

        from swift.llm import InferRequest

        data = None
        previous_answer = None
        for round_num in range(total_rounds):
            data = build_stream_window(
                video_extractor=video_extractor,
                round_num=round_num,
                fps=args.fps,
                system=SYSTEM_PROMPT,
                question=question,
                question_time=0,
                data=data,
                answer=previous_answer,
            )
            response = run_single_infer(engine, InferRequest(**data))
            response_type, response_body = parse_response(response)
            start_sec = round_num / args.fps
            end_sec = (round_num + 1) / args.fps
            is_new_event = response_type == STATE_RESPONSE and previous_answer != response
            ts_array = np.load(timestamps_path)
            start_st = format_st(second2timestamp(start_sec, ts_array))
            end_st = format_st(second2timestamp(end_sec, ts_array))

            print(
                f'[{round_num:04d}] '
                f'<{format_seconds(start_sec)}s-{format_seconds(end_sec)}s> '
                f'<{start_st}-{end_st}> '
                f'{response}'
            )
            if is_new_event:
                print(f'[event] {response}')

            round_record = build_round_record(
                round_num=round_num,
                start_sec=start_sec,
                end_sec=end_sec,
                start_st=start_st,
                end_st=end_st,
                response=response,
                response_type=response_type,
                response_body=response_body,
                is_new_event=is_new_event,
            )
            round_records.append(round_record)

            previous_answer = response
    except Exception as e:
        print(e)
    return round_records


def main():
    args = parse_args()
    json_path = ensure_parent_dir(args.save_json)
    video_folder = ensure_parent_dir(args.video_folder)
    video_paths = []

    try:
        results = {}
        engine, resolved_model_path = load_engine(
            model_path=args.model_path,
            adapter_path=args.adapter_path,
            backend=args.backend,
        )

        for f in os.listdir(video_folder):
            if f.endswith('.mp4'):
                full_path = os.path.join(video_folder, f)
                video_paths.append(full_path)

        for i, video_path in enumerate(video_paths):
            print('=' * 40)
            print(f"[video {i:04d}] {video_path}")
            timestamps_path = video_path.replace('.mp4', '_timestamps.npy')
            if not os.path.exists(timestamps_path):
                print(f"{timestamps_path} not exists.")
                continue
            result = single_infer(video_path, timestamps_path, args, engine, resolved_model_path)
            results[video_path] = result

        with open(json_path, 'w') as f:
            json_data = []
            for video_file, result in results.items():
                feedback_data = {
                    'mini_episode_id': video_file,
                    'pred_feedbacks': [],
                    'pred_feedback_timestamps': []
                }
                for record in result:
                    if record['is_new_event']:
                        feedback_data['pred_feedbacks'].append(record['response_body'])
                        feedback_data['pred_feedback_timestamps'].append(record['start_st'])
                json_data.append(feedback_data)
            json.dump(json_data, f)
            f.flush()
    except Exception as e:
        print(e)


if __name__ == '__main__':
    main()