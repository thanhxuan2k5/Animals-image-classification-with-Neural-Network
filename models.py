import torch
import torch.nn as nn

class SimpleNeuralNetwork(nn.Module):
    def __init__(self, num_classes=10):
        super().__init__()
        self.flatten = nn.Flatten()  # chuyển về tensor 2 chiều
        self.fc = nn.Sequential(
            nn.Linear(in_features=3 * 32 * 32, out_features=256),
            nn.ReLU(),
            nn.Linear(in_features=256, out_features=512),
            nn.ReLU(),
            nn.Linear(in_features=512, out_features=1024),
            nn.ReLU(),
            nn.Linear(in_features=1024, out_features=512),
            nn.ReLU(),
            nn.Linear(in_features=512, out_features=num_classes),
            nn.ReLU()
        )

    def forward(self, x):
        x = self.flatten(x)
        x = self.fc(x)
        return x


if __name__ == '__main__':
    model = SimpleNeuralNetwork()
    input_data = torch.randn(8, 3, 32, 32)
    result = model(input_data)
    print(result.shape)
    # print(result)


# class SimpleNeuralNetwork(nn.Module):
    # def __init__(self, num_classes=10):
    #     super().__init__()
    #     self.flatten = nn.Flatten() #chuyển về tensor 2 chiều
    #     self.fc1 = nn.Sequential(
    #         nn.Linear(in_features=3*32*32, out_features=256),
    #         nn.ReLU()
    #     )
    #     self.fc2 = nn.Sequential(
    #         nn.Linear(in_features=256, out_features=512),
    #         nn.ReLU()
    #     )
    #     self.fc3 = nn.Sequential(
    #         nn.Linear(in_features=512, out_features=1024),
    #         nn.ReLU()
    #     )
    #     self.fc4 = nn.Sequential(
    #         nn.Linear(in_features=1024, out_features=512),
    #         nn.ReLU()
    #     )
    #     self.fc5 = nn.Sequential(
    #         nn.Linear(in_features=512, out_features=num_classes),
    #         nn.ReLU()
    #     ) #có thể dùng cách giảm thẳng từ (1024-numclasses)