import pickle

from mpmath.identification import transforms
from torch.utils.data import Dataset, DataLoader
from torchvision.datasets import ImageFolder
from torchvision.transforms import ToTensor, Resize, Compose #compose là kết hợp nhiều bước với nhau
import os
import numpy as np
import cv2
from PIL import Image
import cv2


class AnimalDataset(Dataset):
    def __init__(self, root, train = True, transforms=None):
        # self.root = root nếu như ở ngoài hàm init thì cần dùng đến self.root
        if train:
            mode = "train"
        else:
            mode = "test"
        root = os.path.join(root, mode)
        self.transforms = transforms
        # print(os.listdir(self.root))  #hiển thị các folder con trong train và sau đó lấy ra để cho vào catagories
        self.catagories = ['butterfly', 'cat', 'chicken', 'cow', 'dog', 'elephant',
                           'horse', 'sheep', 'spider','squirrel']
        self.images_path = []
        self.labels = []
        #dùng enumerate để lấy labels dạng chỉ số
        for i, catagory in enumerate(self.catagories):
            data_files_path = os.path.join(root, catagory)
            #print(data_files_path) in ra đường dẫn ảnh
            for file_name in os.listdir(data_files_path):
                #print(file_name) tên ảnh
                file_path = os.path.join(data_files_path, file_name)
                #input(file_path) in ra thử 1 cái
                self.images_path.append(file_path)
                self.labels.append(i)



    def __len__(self):
        return len(self.labels)
    def __getitem__(self, idx):
        image_path = self.images_path[idx]
        image = Image.open(image_path).convert('RGB')  #chuyển hết nh sang ảnh màu 3 kênh
        label = self.labels[idx]
        # image = cv2.imread(image_path)
        if self.transforms:
            image = self.transforms(image)
        label = self.labels[idx]
        return image, label



if __name__ == '__main__':
    root = "data/animals"
    transform = Compose([
        Resize((200, 200)),
        ToTensor(),
    ])
    epochs = 10
    dataset = AnimalDataset(root=root, train = True, transforms=transform)
    #print(dataset.root) #hiển thị đường dẫn đến train
    # image, label = dataset.__getitem__(4500)
    # image.show()
    # # cv2.imshow("image", image)
    # # cv2.waitKey(0)
    # print(label)
    training_dataloader = DataLoader(
        dataset=dataset,
        batch_size=8,
        num_workers=4,  # số nhân, tất cả thì(-1)
        shuffle=True,  # tráo item
        drop_last=False,
    )
    #for epoch in range(epochs):
    for images, labels in training_dataloader:
        print(images.shape)
        print(labels)

