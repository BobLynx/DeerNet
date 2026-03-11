#pragma once

#include <iostream>
#include <vector>
#include <torch/torch.h>

class DeerNetImpl : torch::nn::Module {
public:
	torch::nn::Conv2d conv1_1 = torch::nn::Conv2d{nullptr};
	// torch::nn::Relu() act1_1 = torch::nn::ReLU();
	torch::nn::BatchNorm2d bn1_1 = torch::nn::BatchNorm2d{nullptr};
	// torch::nn::Conv2d conv1_2 = torch::nn::Conv2d{nullptr};
	// self.act1_2 = torch::nn::ReLU();
	torch::nn::MaxPool2d pool1 = torch::nn::MaxPool2d{nullptr};

	torch::nn::Conv2d conv2_1 = torch::nn::Conv2d{nullptr};
	torch::nn::BatchNorm2d bn2_1 = torch::nn::BatchNorm2d{nullptr};
	// self.act2_1 = torch::nn::ReLU();
	// torch::nn::Conv2d conv2_2 = torch::nn::Conv2d{nullptr};
	// self.act2_2 = torch::nn::ReLU();
	// torch::nn::Conv2d conv2_3 = torch::nn::Conv2d{nullptr};
	// self.act2_3 = torch::nn::ReLU();
	torch::nn::MaxPool2d pool2 = torch::nn::MaxPool2d{nullptr};

	torch::nn::Conv2d conv3_1 = torch::nn::Conv2d{nullptr};
	torch::nn::BatchNorm2d bn3_1 = torch::nn::BatchNorm2d{nullptr};
	// self.act3_1 = torch::nn::ReLU();
	// torch::nn::Conv2d conv3_2 = torch::nn::Conv2d{nullptr};
	// self.act3_2 = torch::nn::ReLU();
	// torch::nn::Conv2d conv3_3 = torch::nn::Conv2d{nullptr};
	// self.act3_3 = torch::nn::ReLU();
	torch::nn::MaxPool2d pool3 = torch::nn::MaxPool2d{nullptr};

	torch::nn::Conv2d conv4_1 = torch::nn::Conv2d{nullptr};
	torch::nn::BatchNorm2d bn4_1 = torch::nn::BatchNorm2d{nullptr};
	torch::nn::MaxPool2d pool4 = torch::nn::MaxPool2d{nullptr};

	torch::nn::Conv2d conv5_1 = torch::nn::Conv2d{nullptr};
	torch::nn::BatchNorm2d bn5_1 = torch::nn::BatchNorm2d{nullptr};
	torch::nn::AdaptiveAvgPool2d pool5 = torch::nn::AdaptiveAvgPool2d{nullptr};

	torch::nn::Linear out = torch::nn::Linear{nullptr};

	DeerNetImpl();

	torch::Tensor forward(torch::Tensor x);

};

TORCH_MODULE(DeerNet);