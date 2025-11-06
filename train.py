import torch
import torch.nn.functional as F
import torch.nn as nn
import torch.utils.data.dataset as Dataset
from torch.utils.data import DataLoader
from torch.optim.lr_scheduler import CosineAnnealingLR, LinearLR, SequentialLR
import argparse
import os
from torchvision import datasets, transforms
from model import whl_model
from tqdm import tqdm
from sklearn.metrics import classification_report, accuracy_score
import matplotlib.pyplot as plt
import datetime

train_transform = transforms.Compose([
    transforms.Resize([224, 224]),
    transforms.RandomHorizontalFlip(),
    transforms.RandomResizedCrop(224, scale=(0.8, 1.0)),     
    transforms.RandomRotation(15),         
    transforms.ToTensor(),                 
    transforms.Normalize(mean=[0.485, 0.456, 0.406], 
                         std=[0.229, 0.224, 0.225])  
])
val_transform = transforms.Compose([
    transforms.Resize([224, 224]),
    transforms.ToTensor(),                 
    transforms.Normalize(mean=[0.485, 0.456, 0.406], 
                         std=[0.229, 0.224, 0.225])  
])
def prepare_dataset(root, batchsize = 64):
    train_path = os.path.join(root, 'train')
    val_path = os.path.join(root, 'val')
    train_set = datasets.ImageFolder(root=train_path, transform=train_transform)
    val_set = datasets.ImageFolder(root=val_path, transform=val_transform)
    train_loader = DataLoader(train_set, batch_size=batchsize, shuffle = True, num_workers=4, pin_memory=True)
    val_loader = DataLoader(val_set, batch_size=batchsize, shuffle = False, num_workers=4, pin_memory=True)
    return train_set, val_set, train_loader, val_loader

def save_checkpoint(state, epoch, args, filename='ckpt'):
    root = args.output_dir
    filename = filename + '_' + str(epoch) + '.pth'
    if not os.path.exists(root):
        os.makedirs(root)
    filename = os.path.join(root, filename)
    torch.save(state, filename)
    
def train(args):
    # 创建日志文件夹
    log_dir = 'logs'
    if not os.path.exists(log_dir):
        os.makedirs(log_dir)
    log_filename = os.path.join(log_dir, f"train_log_{datetime.datetime.now().strftime('%Y%m%d-%H%M%S')}.txt")

    device = torch.device("cuda" if torch.cuda.is_available() else "mps")
    model = whl_model().to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    num_epochs = 100
    if args.scheduler == 'cosine':
        scheduler = CosineAnnealingLR(optimizer, T_max=num_epochs, eta_min=0)
        print("Using CosineAnnealingLR scheduler.")
    elif args.scheduler == 'warmup_cosine':
        warmup_epochs = 5
        # 预热调度器
        warmup_scheduler = LinearLR(optimizer, start_factor=0.1, end_factor=1.0, total_iters=warmup_epochs)
        # 余弦退火调度器
        cosine_scheduler = CosineAnnealingLR(optimizer, T_max=num_epochs - warmup_epochs, eta_min=3e-5)
        scheduler = SequentialLR(optimizer, schedulers=[warmup_scheduler, cosine_scheduler], milestones=[warmup_epochs])
        print("Using Warmup + CosineAnnealingLR scheduler.")
    
    root = './Dataset'
    train_set, val_set, train_loader, val_loader = prepare_dataset(root, batchsize=32)

    class_names = val_set.classes
    train_accuracies = []
    val_accuracies = []
    val_epochs = []
    train_losses = []

    # 早停参数
    patience = 10  # 如果验证准确率连续10轮没有提升，则早停
    best_val_acc = 0.0
    epochs_no_improve = 0

    step = 0
    for epoch in range(num_epochs):
        model.train()
        running_loss = 0.0
        batch_count = 0

        train_correct = 0
        train_total = 0
        
        with tqdm(train_loader, desc=f"Train {epoch+1}/{num_epochs}", unit="batch") as pbar:
            for input_images, labels in pbar:
                input_images = input_images.to(device)
                labels = labels.to(device)
                optimizer.zero_grad()
                x = model(input_images)
                loss = criterion(x, labels)
                
                # 计算训练准确率
                _, preds = x.max(1)
                train_total += labels.size(0)
                train_correct += (preds == labels).sum().item()

                loss.backward()
                optimizer.step()

                running_loss += loss.item()
                batch_count += 1
                step += 1
                avg_loss = running_loss / batch_count
                pbar.set_postfix(loss=f'{avg_loss:.4f}', lr=f'{scheduler.get_last_lr()[0]:.6f}')
        train_losses.append(avg_loss)

        epoch_train_acc = train_correct / train_total
        train_accuracies.append(epoch_train_acc)
        tqdm.write(f"Epoch {epoch+1} Train Acc: {epoch_train_acc:.4f}")

        # 每个epoch都进行验证
        model.eval()
        all_labels = []
        all_preds = []
        with torch.no_grad():
            for input_images, labels in tqdm(val_loader, desc=f"Val {epoch+1}/{num_epochs}", leave=False):
                input_images = input_images.to(device)
                labels = labels.to(device)
                
                output = model(input_images)
                _, preds = output.max(1)

                all_labels.extend(labels.cpu().numpy())
                all_preds.extend(preds.cpu().numpy())

        # 计算并存储验证准确率
        val_acc = accuracy_score(all_labels, all_preds)
        val_accuracies.append(val_acc)
        val_epochs.append(epoch + 1)
        tqdm.write(f"Epoch {epoch+1} Val Acc: {val_acc:.4f}")

        # 每10个epoch打印并记录classification_report
        if (epoch + 1) % 10 == 0:
            print(f"\nClassification Report for Epoch {epoch+1}:\n")
            report = classification_report(all_labels, all_preds, target_names=class_names, digits=4)
            print(report)
            with open(log_filename, 'a') as f:
                f.write(f"--- Epoch {epoch+1} ---\n")
                f.write(report)
                f.write("\n\n")

            save_checkpoint({
                'epoch': epoch + 1,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
            }, epoch=epoch + 1, args=args)

        # 早停逻辑
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            epochs_no_improve = 0
            # 可以选择在这里保存最佳模型
            save_checkpoint({
                'epoch': epoch + 1,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
            }, epoch='best', args=args)
        else:
            epochs_no_improve += 1
        
        if epochs_no_improve >= patience:
            print(f"\nEarly stopping triggered after {epoch + 1} epochs due to no improvement in validation accuracy for {patience} consecutive epochs.")
            break

        scheduler.step()

    # 训练结束后绘制曲线
    epochs_ran = len(train_accuracies)
    plt.figure(figsize=(10, 5))
    plt.plot(range(1, epochs_ran + 1), train_accuracies, label='Train Accuracy')
    plt.plot(val_epochs, val_accuracies, label='Validation Accuracy', marker='o')
    plt.title('Training and Validation Accuracy')
    plt.xlabel('Epochs')
    plt.ylabel('Accuracy')
    plt.legend()
    plt.grid(True)
    plt.savefig('training_curve.png')
    print("\nTraining curve saved to training_curve.png")

    # 训练结束后绘制损失曲线
    plt.figure(figsize=(10, 5))
    plt.plot(range(1, epochs_ran + 1), train_losses, label='Train Loss')
    plt.title('Training Loss Curve')
    plt.xlabel('Epochs')
    plt.ylabel('Loss')
    plt.legend()
    plt.grid(True)
    plt.savefig('training_loss_curve.png')
    print("Training loss curve saved to training_loss_curve.png")


def evaluate(ckpt_path, root='./Dataset', batchsize=32):
    """
    加载指定的 checkpoint，在验证集上评估模型，并打印详细的分类报告。
    
    Args:
        ckpt_path (str): 模型权重文件 (.pth) 的路径。
        root (str): 数据集根目录。
        batchsize (int): 评估时使用的批量大小。
    """
    # 1. 设置设备
    device = torch.device("cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu"))
    print(f"Using device: {device} for evaluation")

    # 2. 准备验证数据集
    train_set, val_set, train_loader, val_loader = prepare_dataset(root, batchsize=32)
    class_names = val_set.classes
    num_classes = len(class_names)

    # 3. 加载模型
    # 确保模型实例化时传入了正确的类别数
    model = whl_model(num_classes=num_classes).to(device)
    
    print(f"Loading checkpoint from: {ckpt_path}")
    checkpoint = torch.load(ckpt_path, map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()

    # 4. 开始评估
    all_labels = []
    all_preds = []
    with torch.no_grad():
        for input_images, labels in tqdm(val_loader, desc="Evaluating"):
            input_images = input_images.to(device)
            
            output = model(input_images)
            _, preds = output.max(1)
            
            all_labels.extend(labels.cpu().numpy())
            all_preds.extend(preds.cpu().numpy())

    # 5. 计算并打印评估结果
    print(f"\n--- Evaluation Report for {os.path.basename(ckpt_path)} ---")
    
    # 计算总体准确率
    accuracy = accuracy_score(all_labels, all_preds)
    print(f"Overall Accuracy: {accuracy:.4f}\n")
    
    report = classification_report(all_labels, all_preds, target_names=class_names, digits=4)
    print(report)
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Train a model with different schedulers.')
    parser.add_argument('--scheduler', type=str, default='cosine', choices=['cosine', 'warmup_cosine'],
                        help='Type of learning rate scheduler to use (cosine or warmup_cosine)')
    parser.add_argument('--output_dir', type=str, default='checkpoints',
                        help='Directory to save checkpoints')
    args = parser.parse_args()
    train(args)
    # evaluate('/Users/wanghaolin/Desktop/人工智能原理/project2/checkpoints/ckpt_50.pth')
# import torch
# import torch.nn.functional as F
# import torch.nn as nn
# import torch.utils.data.dataset as Dataset
# from torch.utils.data import DataLoader
# from torch.optim.lr_scheduler import CosineAnnealingLR

# import os
# from torchvision import datasets, transforms
# from model import whl_model
# from tqdm import tqdm
# train_transform = transforms.Compose([
#     transforms.Resize([224, 224]),
#     transforms.RandomHorizontalFlip(),     
#     transforms.RandomRotation(10),         
#     transforms.ToTensor(),                 
#     transforms.Normalize(mean=[0.485, 0.456, 0.406], 
#                          std=[0.229, 0.224, 0.225])  
# ])
# val_transform = transforms.Compose([
#     transforms.Resize([224, 224]),
#     transforms.ToTensor(),                 
#     transforms.Normalize(mean=[0.485, 0.456, 0.406], 
#                          std=[0.229, 0.224, 0.225])  
# ])
# def prepare_dataset(root, batchsize = 32):
#     train_path = os.path.join(root, 'train')
#     val_path = os.path.join(root, 'val')
#     train_set = datasets.ImageFolder(root=train_path, transform=train_transform)
#     val_set = datasets.ImageFolder(root=val_path, transform=val_transform)
#     train_loader = DataLoader(train_set, batch_size=batchsize, shuffle = True)
#     val_loader = DataLoader(val_set, batch_size=batchsize, shuffle = False)
#     return train_set, val_set, train_loader, val_loader

# def save_checkpoint(state, epoch, filename='ckpt', root='./checkpoints'):
#     filename = filename + '_' + str(epoch) + '.pth'
#     if not os.path.exists(root):
#         os.makedirs(root)
#     filename = os.path.join(root, filename)
#     torch.save(state, filename)
    
# def train():
#     device = torch.device("cuda" if torch.cuda.is_available() else "mps")
#     model = whl_model().to(device)
#     model.train()
#     criterion = nn.CrossEntropyLoss()
#     optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
#     num_epochs = 40
#     scheduler = CosineAnnealingLR(optimizer, T_max=num_epochs, eta_min=0)
#     root = './Dataset'
#     datasets = prepare_dataset(root, batchsize=32)
#     train_set, val_set, train_loader, val_loader = datasets
#     step = 0
#     for epoch in range(num_epochs):
#         model.train()
#         running_loss = 0.0
#         batch_count = 0
#         with tqdm(train_loader, desc=f"Train {epoch+1}/{num_epochs}", unit="batch") as pbar:
#             for input_images, labels in pbar:
#                 input_images = input_images.to(device)
#                 labels = labels.to(device)
#                 optimizer.zero_grad()
#                 x = model(input_images)
#                 loss = criterion(x, labels)
#                 loss.backward()
#                 optimizer.step()

#                 running_loss += loss.item()
#                 batch_count += 1
#                 step += 1
#                 avg_loss = running_loss / batch_count
#                 pbar.set_postfix(loss=f'{avg_loss:.4f}', lr=f'{scheduler.get_last_lr()[0]:.6f}')

#         if (epoch + 1) % 10 == 0:
#             model.eval()
#             val_loss = 0
#             correct = 0
#             total_num = 0
#             with torch.no_grad():
#                 for input_images, labels in tqdm(val_loader, desc=f"Val {epoch+1}/{num_epochs}", leave=False):
#                     input_images = input_images.to(device)
#                     labels = labels.to(device)
#                     bs = labels.shape[0]
#                     output = model(input_images)
#                     val_loss += criterion(output, labels).item() * bs
#                     _, preds = output.max(1)
#                     correct += preds.eq(labels).sum().item()
#                     total_num += bs
#                 avg_val_loss = val_loss / total_num
#                 acc = correct / total_num
#             tqdm.write(f'Epoch {epoch+1} -> Val avg_loss: {avg_val_loss:.4f}, acc: {acc:.4f}')
#             save_checkpoint({
#                 'epoch': epoch + 1,
#                 'model_state_dict': model.state_dict(),
#                 'optimizer_state_dict': optimizer.state_dict(),
#                 'val_loss': avg_val_loss
#             }, epoch=epoch + 1, filename='ckpt')
        
#         scheduler.step()

# if __name__ == "__main__":
#     train()