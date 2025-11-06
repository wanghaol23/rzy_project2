import torch
import argparse
import os
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
from model import whl_model
from tqdm import tqdm
from sklearn.metrics import classification_report, accuracy_score

def prepare_dataset(root, batchsize=32):
    """
    准备验证数据集加载器。
    """
    val_transform = transforms.Compose([
        transforms.Resize([224, 224]),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std=[0.229, 0.224, 0.225])
    ])
    val_path = os.path.join(root, 'val')
    if not os.path.isdir(val_path):
        raise FileNotFoundError(f"Validation directory not found at: {val_path}")
        
    val_set = datasets.ImageFolder(root=val_path, transform=val_transform)
    val_loader = DataLoader(val_set, batch_size=batchsize, shuffle=False, num_workers=4, pin_memory=True)
    return val_set, val_loader

def evaluate(ckpt_path, dataroot):
    """
    加载指定的 checkpoint，在验证集上评估模型，并打印详细的分类报告。
    
    Args:
        ckpt_path (str): 模型权重文件 (.pth) 的路径。
        dataroot (str): 数据集根目录。
    """
    # 1. 检查权重文件是否存在
    if not os.path.exists(ckpt_path):
        print(f"Error: Checkpoint file not found at '{ckpt_path}'")
        return

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    try:
        val_set, val_loader = prepare_dataset(root=dataroot)
    except FileNotFoundError as e:
        print(e)
        return
        
    class_names = val_set.classes
    num_classes = len(class_names)

    model = whl_model(num_classes=num_classes).to(device)
    
    print(f"Loading checkpoint from: {ckpt_path}")
    checkpoint = torch.load(ckpt_path, map_location=device)

    if 'model_state_dict' in checkpoint:
        model.load_state_dict(checkpoint['model_state_dict'])
    else:
        model.load_state_dict(checkpoint)
        
    model.eval()

    all_labels = []
    all_preds = []
    with torch.no_grad():
        for images, labels in tqdm(val_loader, desc="Evaluating"):
            images = images.to(device)
            
            output = model(images)
            _, preds = output.max(1)
            
            all_labels.extend(labels.cpu().numpy())
            all_preds.extend(preds.cpu().numpy())

    # 6. 计算并打印评估结果
    print(f"\n--- Evaluation Report for {os.path.basename(ckpt_path)} ---")
    
    accuracy = accuracy_score(all_labels, all_preds)
    print(f"Overall Accuracy: {accuracy:.4f}\n")
    
    report = classification_report(all_labels, all_preds, target_names=class_names, digits=4)
    print(report)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Evaluate a trained butterfly classification model.')
    parser.add_argument('-c', '--checkpoint', type=str, required=True,
                        help='Path to the model checkpoint (.pth) file for evaluation.')
    parser.add_argument('--dataroot', type=str, default='./Dataset',
                        help='Root directory of the dataset.')
    
    args = parser.parse_args()
    
    evaluate(args.checkpoint, args.dataroot)