#pragma once

#include <iostream>
#include <vector>
#include <torch/torch.h>

class DeerNetImpl : public torch::nn::Module {
public:
	torch::nn::Sequential block1 = torch::nn::Sequential{nullptr};
	torch::nn::Sequential block2 = torch::nn::Sequential{nullptr};
	torch::nn::Sequential block3 = torch::nn::Sequential{nullptr};
	torch::nn::Sequential block4 = torch::nn::Sequential{nullptr};
	torch::nn::Sequential block5 = torch::nn::Sequential{nullptr};

	torch::nn::Linear out = torch::nn::Linear{nullptr};

	DeerNetImpl();

	torch::Tensor forward(torch::Tensor x);

};

TORCH_MODULE(DeerNet);