
import pickle
from torch.utils.data import Dataset
from torchvision.datasets import ImageFolder
import os
import numpy as np
import cv2

'''dataset = ImageFolder(root="data/animals/train")
print(dataset.class_to_idx)  #in ra số class
image, label = dataset.__getitem__(13657)
print(label)
image.show()'''

class MyDataset(Dataset):
    def __init__(self, root, train=True):
        if train:
            data_files = []
            for i in range(1,6):
                path = os.path.join(root, "data_batch_{}".format(i))
                data_files.append(path)
        else:
            data_files = [os.path.join(root,"test_batch")]
        #print(data_file)
        self.images = []
        self.labels = []


        for data_file in data_files:
            with open(data_file, "rb") as fo:
                data = pickle.load(fo, encoding="bytes")


                self.images.extend(data[b'data'])
                self.labels.extend(data[b'labels'])


    def __len__(self):
        return len(self.images)

    def __getitem__(self, item):
        iamge = self.images[item]
        label = self.labels[item]
        return iamge, label


if __name__ == '__main__':
    dataset = MyDataset(root="data/cifar-10-batches-py", train=True)
    image, label = dataset.__getitem__(234)
    # image = np.reshape(image, (32, 32, 3))
    image = np.reshape(image, (3, 32, 32))
    image = np.transpose(image, (1, 2, 0))
    print(image.dtype)
    print(label)
    cv2.imshow("image", cv2.resize(image, (320, 320)))
    cv2.waitKey(0)
