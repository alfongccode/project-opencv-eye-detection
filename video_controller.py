import cv2
import config
from pathlib import Path
from functools import reduce

# Video session object for manage session
class VideoSession:
    BASE_DIR = Path(__file__).resolve().parent
    process_pipeline = []
    n_frames = 0

    def __init__(self,
            source = 0,
            output={"record_path": BASE_DIR / "records" / "output.mp4", "codec": "mp4v", "FPS": 30.0, "frame_width": None, "frame_height": None },
            FPS_LIMIT=config.FPS_LIMIT,
        ):
        self.FPS_LIMIT = FPS_LIMIT
        self.source = source
        self.output = output
        self.stream = None
    
    def start(self, record=False):
        self.record = record
        self.stream = cv2.VideoCapture(self.source)
        if self.record:
            frame_width = self.output.get("frame_width") or int(self.stream.get(cv2.CAP_PROP_FRAME_WIDTH))
            frame_height = self.output.get("frame_height") or int(self.stream.get(cv2.CAP_PROP_FRAME_HEIGHT))
            fourcc = cv2.VideoWriter_fourcc(*self.output.get("codec"))
            self.output = cv2.VideoWriter(self.output.get("record_path"), fourcc, self.output.get("FPS"), (frame_width, frame_height))
        return self
        
    def get_frame(self):
        return self.stream.read()
        
    def next_frame(self):
        self.n_frames += 1
        ret, frame = self.get_frame()
        
        if not ret:
            raise Exception('Error recovering frame')
        
        return frame
    
    def execute_loop_processing_pipeline(self, process_pipeline=[], break_key='q'):
        self.process_pipeline = process_pipeline
        while True:
            frame = self.next_frame()
            if self.process_pipeline:
                frame = reduce(lambda prev, curr: curr(prev), self.process_pipeline, frame)

            if self.record:
                self.output.write(frame)

            cv2.imshow("EYE VIEW", frame)

            if cv2.waitKey(1) & 0xFF == ord(break_key):
                break
        self.release()
    
    def release(self):
        self.stream.release()
        if self.record:
            self.output.release()
        cv2.destroyAllWindows()
    
    def execute_on_fps_slice(self, fn, *args, **kwargs):
        if self.n_frames % self.FPS_LIMIT == 0:
            fn(*args, **kwargs)