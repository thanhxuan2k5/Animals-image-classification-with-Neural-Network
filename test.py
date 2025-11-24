from torchvision.datasets import CIFAR10

dataset = CIFAR10(root='./data', train=True, download=True)

image, label = dataset.__getitem__(1300)
print(label)
image.show()