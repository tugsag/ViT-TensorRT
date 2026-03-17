import os
import torch
from torch.utils.data import DataLoader
from torch.nn.parallel import DistributedDataParallel
from torch.nn import CrossEntropyLoss
from torch.utils.data.distributed import DistributedSampler
from torchvision.datasets import CIFAR10
import torchvision.transforms as T
import torchmetrics

from accelerate import Accelerator
from tqdm.auto import tqdm

from model import ViT


def build_dataloaders(distributed=False):
    train_T = T.Compose([
        T.ToTensor(),
        T.RandomHorizontalFlip(),
        T.ColorJitter(0.2, 0.2, 0.2),
        T.RandomAffine(10, translate=(0.1, 0.1)),
        T.Normalize((0.4914, 0.4822, 0.4465), (0.247, 0.243, 0.261))  # https://github.com/kuangliu/pytorch-cifar/issues/19
    ])

    test_T = T.Compose([
        T.ToTensor(),
        T.Normalize((0.4914, 0.4822, 0.4465), (0.247, 0.243, 0.261))
    ])

    
    cifar_train = CIFAR10('data', train=True, transform=train_T, download=False)
    cifar_test = CIFAR10('data', train=False, transform=test_T, download=False)

    print(F"Train shape: {len(cifar_train)}, test shape: {len(cifar_test)}")

    if distributed:
        torch.distributed.init_process_group(backend="nccl")
    
        train_sampler = DistributedSampler(cifar_train, num_replicas=1, rank=0, shuffle=True)
        test_sampler = DistributedSampler(cifar_test, num_replicas=1, rank=0, shuffle=True)
        train_loader = DataLoader(cifar_train, batch_size=1024, num_workers=8, sampler=train_sampler)
        test_loader = DataLoader(cifar_test, batch_size=1024, num_workers=8, sampler=test_sampler)
    
    else:
        train_loader = DataLoader(cifar_train, batch_size=4096, num_workers=8, shuffle=True)
        test_loader = DataLoader(cifar_test, batch_size=4096, num_workers=8, shuffle=True)

    return train_loader, test_loader

def train_raw_torch(train_loader, model, num_epochs=10, device='cuda:0', save_path=None):
    metric = torchmetrics.classification.Accuracy(task='multiclass', num_classes=10)
    model.metric = metric
    model = model.to(device)

    model = DistributedDataParallel(model, device_ids=[0])
    optim = torch.optim.AdamW(model.parameters())
    loss_fn = CrossEntropyLoss(label_smoothing=0.1)

    for epoch in range(num_epochs):
        model.train()
        train_loader.sampler.set_epoch(epoch)

        train_loss = 0
        for batch in tqdm(train_loader):
            inputs, targets = batch[0].to(device), batch[1].to(device)
            optim.zero_grad()
            with torch.amp.autocast('cuda'):
                output = model(inputs)
                loss = loss_fn(output, targets)

            train_loss += loss.detach().cpu().item()
            loss.backward()
            optim.step()

            acc = metric(torch.argmax(torch.softmax(output, dim=1), dim=1), targets)
        
        print("loss: ", train_loss / len(train_loader))
        print("acc: ", metric.compute().cpu().item())

        metric.reset()

    torch.distributed.barrier()

    if torch.distributed.get_rank() == 0:
        if save_path is not None:
            state_dict = model.module.state_dict()
            torch.save(state_dict, save_path)

    torch.distributed.destroy_process_group()

def train_accel(train_loader, model, num_epochs=10, save_path=None):
    optim = torch.optim.AdamW(model.parameters())
    loss_fn = CrossEntropyLoss(label_smoothing=0.1)

    accel = Accelerator()

    metric = torchmetrics.classification.Accuracy('multiclass', num_classes=10).to(accel.device)

    model, optim, loader = accel.prepare(model, optim, train_loader)

    for epoch in range(num_epochs):
        model.train()
        
        total_loss = 0
        correct = 0
        total_samples = 0
        for batch in tqdm(loader):
            inputs, targets = batch
            optim.zero_grad()

            output = model(inputs)
            loss = loss_fn(output, targets)
            
            accel.backward(loss)
            optim.step()

            metric(output, targets)

        acc = metric.compute()
        if accel.is_main_process:
            print(f"Epoch {epoch}: Acc {acc:.4f}")

        metric.reset()

    accel.wait_for_everyone()

    model = accel.unwrap_model(model)
    if save_path is not None:
        accel.save_model(model, save_path)

if __name__ == '__main__':
    model = ViT(10, block_num=8, img_size=32, patch_size=16, in_channels=3, embed_dim=128)
    train_loader, test_loader = build_dataloaders(distributed=True)
    train_raw_torch(train_loader, model, save_path='raw_vit.pt')
    # train_accel(train_loader, model, save_path='accel_vit.pt')

