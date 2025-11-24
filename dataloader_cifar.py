from torchvision.datasets import CIFAR10
from torch.utils.data import DataLoader, Dataset
from torchvision.transforms import ToTensor
from cifar10_dataset import MyDataset
import numpy as np
if __name__ == '__main__':
    training_data = CIFAR10(root="data",train=True, transform=ToTensor()) #dataset sẵn
    #training_data = MyDataset(root="data",train=True) #dataset tự xây
    # image, label = training_data.__getitem__(1234)
    training_dataloader = DataLoader(
        dataset= training_data,
        batch_size=16,
        num_workers=4,  #số nhân, tất cả thì(-1)
        shuffle=True, #tráo item
        drop_last=False,
    )

    for images, labels in training_dataloader:
        print(images.shape)
        print(labels)



