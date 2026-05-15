import json
import pandas as pd

from pathlib import Path
from src.data.preprocessing import preprocess_caption

def group_captions(df: pd.DataFrame) -> pd.DataFrame:
    """
    Group multiple captions per image
    Output: image | caption_list
    """

    grouped_df = (
        df.groupby("image")["caption"].apply(list).reset_index()
    )

    grouped_df.columns = ["image", "caption_list"]
    return grouped_df

def load_ktvic_data(data_dir: str) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    data_path = Path(data_dir)
    train_json_path = data_path / "raw" / "train_data.json"
    test_json_path = data_path / "raw" / "test_data.json"

    with open(train_json_path, "r", encoding="utf-8") as f:
        train_json = json.load(f)

    with open(test_json_path, "r", encoding="utf-8") as f:
        test_json = json.load(f)

    train_images = {image["id"] : image["filename"] for image in train_json["images"]}
    test_images = {image["id"] : image["filename"] for image in test_json["images"]}

    train_images_dir = data_path / "raw" / "train-images"
    test_images_dir = data_path / "raw" / "public-test-images"

    def preprocess_annotation(annotations, image_map, image_dir):
        data = []

        for ann in annotations:
            image_id = ann["image_id"]
            if image_id in image_map:
                img_path = str(image_dir / image_map[image_id])
                if not Path(img_path).exists(): 
                    continue
                raw_caption   = ann["caption"]
                data.append({
                    "image": img_path,
                    "caption": preprocess_caption(raw_caption),
                    "language": "vi"
                }) 

        return data
    
    train_data = preprocess_annotation(train_json["annotations"], train_images, train_images_dir)
    test_data = preprocess_annotation(test_json["annotations"], test_images, test_images_dir)

    df_train_raw = pd.DataFrame(train_data)
    df_test_raw = pd.DataFrame(test_data)
    
    df_train_grouped = group_captions(df_train_raw)
    df_test_grouped = group_captions(df_test_raw)

    return (
        df_train_raw,
        df_train_grouped,
        df_test_raw,
        df_test_grouped
    )