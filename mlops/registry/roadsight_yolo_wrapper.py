
import mlflow.pyfunc
import pandas as pd
from ultralytics import YOLO

class RoadSightYOLO(mlflow.pyfunc.PythonModel):

    def load_context(self, context):
        self.model = YOLO(context.artifacts["weights"])

    def predict(self, context, model_input, params=None):

        results = []

        for image_path in model_input["image_path"]:
            prediction = self.model.predict(
                source=image_path,
                conf=0.25,
                iou=0.70,
                verbose=False
            )[0]

            detections = []

            if prediction.boxes is not None:
                for i, box in enumerate(prediction.boxes):
                    class_id = int(box.cls[0])
                    detections.append({
                        "class_id": class_id,
                        "class_name": self.model.names[class_id],
                        "confidence": float(box.conf[0]),
                        "bbox": box.xyxy[0].tolist(),
                        "mask": (
                            prediction.masks.xy[i].tolist()
                            if prediction.masks is not None
                            else None
                        )
                    })

            results.append(detections)

        return pd.DataFrame({"predictions": results})
