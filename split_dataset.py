import os
import random
import shutil

def split_dataset(input_dir='/Users/wanghaolin/Desktop/人工智能原理/project2/ButterflyClassificationDataset', output_dir='/Users/wanghaolin/Desktop/人工智能原理/project2/Dataset', split_ratio=0.8, seed=42):
    copy = {'train':0, 'val':0}
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)
    train_path = os.path.join(output_dir, 'train')
    val_path = os.path.join(output_dir, "val")
    os.makedirs(train_path, exist_ok=True)
    os.makedirs(val_path, exist_ok=True)
    all_classes = [f for f in os.listdir(input_dir) if os.path.isdir(os.path.join(input_dir, f))]
    random.seed(seed)
    for cls in all_classes:
        train_cls_path = os.path.join(train_path, cls)
        val_cls_path = os.path.join(val_path, cls)
        os.makedirs(train_cls_path, exist_ok=True)
        os.makedirs(val_cls_path)
        input_cls_path = os.path.join(input_dir, cls)
        images = [image for image in os.listdir(input_cls_path) if image.lower().endswith(('.jpg', '.jpeg', '.png'))]
        train_len = int(len(images)*split_ratio)
        train_images = random.sample(images, train_len)
        val_images = [image for image in images if image not in train_images]
        for image in train_images:
            image_path = os.path.join(input_cls_path, image)
            shutil.copy2(image_path, train_cls_path)
            copy['train'] += 1
        for image in val_images:
            image_path = os.path.join(input_cls_path, image)
            shutil.copy2(image_path, val_cls_path)
            copy['val'] += 1

    print(all_classes)
    print(f'train len is {copy["train"]}')
    print(f'val len is {copy["val"]}')

if __name__ == "__main__":
    split_dataset()