"""Test for torch dropout models."""

from __future__ import annotations

import pytest

from probly.method.dropout import dropout
from tests.probly.torch_utils import count_layers

torch = pytest.importorskip("torch")

from torch import nn  # noqa: E402

from probly.layers.torch import SharedMaskDropout  # noqa: E402


class TestNetworkArchitectures:
    """Test class for different network architectures."""

    def test_shared_mask_inserts_shared_dropout(self, torch_model_small_2d_2d: nn.Sequential) -> None:
        """shared_mask=True inserts SharedMaskDropout layers instead of nn.Dropout."""
        model = dropout(torch_model_small_2d_2d, p=0.5, shared_mask=True)

        count_linear = count_layers(torch_model_small_2d_2d, nn.Linear)
        assert count_layers(model, SharedMaskDropout) == count_linear - 1
        assert count_layers(model, nn.Dropout) == 0

    def test_shared_mask_is_activated_during_sampling(self, torch_model_small_2d_2d: nn.Sequential) -> None:
        """The sampler activates SharedMaskDropout and shares the mask across the batch (layer<->sampler link)."""
        from probly.predictor import predict  # noqa: PLC0415
        from probly.representer.sampler._common import get_sampling_predictor  # noqa: PLC0415

        torch.manual_seed(0)
        model = dropout(torch_model_small_2d_2d, p=0.5, shared_mask=True)
        model.eval()  # 'testing' mode: sampling must re-activate the dropout

        sampling_model, cleanup = get_sampling_predictor(model)
        try:
            shared = next(m for m in sampling_model.modules() if isinstance(m, SharedMaskDropout))
            assert shared.training  # the load-bearing link: the sampler forced the layer to train
            x = torch.ones(8, 2)
            out_a, out_b = predict(sampling_model, x), predict(sampling_model, x)
            assert bool((out_a == out_a[:1]).all())  # shared mask: identical inputs -> identical rows
            assert not torch.equal(out_a, out_b)  # genuinely stochastic across forward passes
        finally:
            cleanup()

    def test_linear_network_with_first_linear(self, torch_model_small_2d_2d: nn.Sequential) -> None:
        """Tests if a model incorporates a dropout layer correctly when a linear layer succeeds it.

        This function verifies that:
        - A dropout layer is added before each linear layer in the model, except for the last linear layer.
        - The structure of the model remains unchanged except for the added dropout layers.
        - Only the specified probability parameter is applied in dropout modifications.

        It performs counts and asserts to ensure the modified model adheres to expectations.

        Parameters:
            torch_model_small_2d_2d: The torch model to be tested, specified as a sequential model.

        Raises:
            AssertionError: If the structure of the model differs in an unexpected manner or if the dropout layer is not
            inserted correctly after linear layers.
        """
        p = 0.5
        model = dropout(torch_model_small_2d_2d, p)

        # count number of nn.Linear layers in original model
        count_linear_original = count_layers(torch_model_small_2d_2d, nn.Linear)
        # count number of nn.Dropout layers in original model
        count_dropout_original = count_layers(torch_model_small_2d_2d, nn.Dropout)
        # count number of nn.Sequential layers in original model
        count_sequential_original = count_layers(torch_model_small_2d_2d, nn.Sequential)

        # count number of nn.Linear layers in modified model
        count_linear_modified = count_layers(model, nn.Linear)
        # count number of nn.Dropout layers in modified model
        count_dropout_modified = count_layers(model, nn.Dropout)
        # count number of nn.Sequential layers in modified model
        count_sequential_modified = count_layers(model, nn.Sequential)

        # check that the model is not modified except for the dropout layer
        assert model is not None
        assert isinstance(model, type(torch_model_small_2d_2d))
        assert (count_linear_original - 1) == count_dropout_modified
        assert count_linear_modified == count_linear_original
        assert count_dropout_original == 0
        assert count_sequential_original == count_sequential_modified

    def test_convolutional_network(self, torch_conv_linear_model: nn.Sequential) -> None:
        """Tests the convolutional neural network modification with added dropout layers.

        This function evaluates whether the given convolutional neural network model
        has been correctly modified to include dropout layers without altering the
        number of other components such as linear, sequential, or convolutional layers.

        Parameters:
            torch_conv_linear_model: The original convolutional neural network model to be tested.

        Raises:
            AssertionError: If the modified model deviates in structure other than
            the addition of dropout layers or does not meet the expected constraints.
        """
        p = 0.5
        model = dropout(torch_conv_linear_model, p)

        # count number of nn.Linear layers in original model
        count_linear_original = count_layers(torch_conv_linear_model, nn.Linear)
        # count number of nn.Dropout layers in original model
        count_dropout_original = count_layers(torch_conv_linear_model, nn.Dropout)
        # count number of nn.Sequential layers in original model
        count_sequential_original = count_layers(torch_conv_linear_model, nn.Sequential)
        # count number of nn.Conv2d layers in original model
        count_conv_original = count_layers(torch_conv_linear_model, nn.Conv2d)

        # count number of nn.Linear layers in modified model
        count_linear_modified = count_layers(model, nn.Linear)
        # count number of nn.Dropout layers in modified model
        count_dropout_modified = count_layers(model, nn.Dropout)
        # count number of nn.Sequential layers in modified model
        count_sequential_modified = count_layers(model, nn.Sequential)
        # count number of nn.Conv2d layers in modified model
        count_conv_modified = count_layers(model, nn.Conv2d)

        # check that the model is not modified except for the dropout layer
        assert model is not None
        assert isinstance(model, type(torch_conv_linear_model))
        assert count_linear_original == count_dropout_modified
        assert count_linear_original == count_linear_modified
        assert count_dropout_original == 0
        assert count_sequential_original == count_sequential_modified
        assert count_conv_original == count_conv_modified

    def test_custom_network(self, torch_custom_model: nn.Module) -> None:
        """Tests the custom model modification with added dropout layers."""
        p = 0.5
        model = dropout(torch_custom_model, p)

        # check if model type is correct
        assert isinstance(model, type(torch_custom_model))
        assert not isinstance(model, nn.Sequential)

    @pytest.mark.skip(reason="Not yet implemented in probly")
    def test_dropout_model(self, torch_dropout_model: nn.Sequential) -> None:
        """Tests the dropout model modification if dropout already exists."""
        p = 0.2
        model = dropout(torch_dropout_model, p)

        # count number of nn.Linear layers in original model
        count_linear_original = count_layers(torch_dropout_model, nn.Linear)
        # count number of nn.Dropout layers in original model
        count_dropout_original = count_layers(torch_dropout_model, nn.Dropout)
        # count number of nn.Dropout layers in modified model
        count_dropout_modified = count_layers(model, nn.Dropout)

        # check that model has no duplicate dropout layers
        assert count_dropout_original == 1
        assert count_linear_original == 2
        assert (count_linear_original - 1) == count_dropout_modified

        # check p value in dropout layer
        for m in model.modules():
            if isinstance(m, nn.Dropout):
                assert m.p == p


class TestPValues:
    """Test class for p-value tests."""

    def test_linear_network_p_value(self, torch_model_small_2d_2d: nn.Sequential) -> None:
        """Tests the Dropout layer's p-value in a given neural network model.

        This function verifies that a Dropout layer inside the provided neural network
        model has the expected p-value after applying the dropout transformation. The
        p-value represents the probability of an element being zeroed during training.

        Parameters:
            torch_model_small_2d_2d: The torch model to be tested for integration

        Raises:
            AssertionError: If the p-value in a Dropout layer does not match the expected value.
        """
        p = 0.5
        model = dropout(torch_model_small_2d_2d, p)

        # check p value in dropout layer
        for m in model.modules():
            if isinstance(m, nn.Dropout):
                assert m.p == p

    def test_conv_network_p_value(self, torch_conv_linear_model: nn.Sequential) -> None:
        """This function tests whether the dropout layer in the convolutional model has the correct probability value.

        Arguments:
            torch_conv_linear_model: A sequential model containing convolutional and linear layers.

        Raises:
            AssertionError: If the probability value in any dropout layer does not match the expected value.
        """
        p = 0.2
        model = dropout(torch_conv_linear_model, p)

        # check p value in dropout layer
        for m in model.modules():
            if isinstance(m, nn.Dropout):
                assert m.p == p


class TestFirstLayer:
    """The first layer, which gets no dropout, is the first layer with parameters."""

    def test_leading_flatten_module_is_not_the_first_layer(self, torch_leading_flatten_model: nn.Module) -> None:
        model = dropout(torch_leading_flatten_model, p=0.25)

        assert isinstance(model.flatten, nn.Flatten)
        assert [type(m) for m in model.linear_relu_stack] == [
            nn.Linear,
            nn.ReLU,
            nn.Dropout,
            nn.Linear,
            nn.ReLU,
            nn.Dropout,
            nn.Linear,
        ]

    def test_leading_parameter_free_modules_in_a_sequential_are_ignored(self) -> None:
        base = nn.Sequential(nn.Flatten(), nn.Identity(), nn.Linear(16, 16), nn.ReLU(), nn.Linear(16, 3))

        model = dropout(base, p=0.25)

        assert [type(m) for m in model] == [nn.Flatten, nn.Identity, nn.Linear, nn.ReLU, nn.Dropout, nn.Linear]

    def test_parameter_free_modules_after_the_output_layer_change_nothing(
        self, torch_trailing_activation_model: nn.Module
    ) -> None:
        model = dropout(torch_trailing_activation_model, p=0.25)

        assert isinstance(model.fc1, nn.Linear)
        assert [type(m) for m in model.fc2] == [nn.Dropout, nn.Linear]
        assert [type(m) for m in model.fc3] == [nn.Dropout, nn.Linear]

    def test_model_whose_only_linear_layer_is_the_first_layer_raises(self) -> None:
        with pytest.raises(ValueError, match="dropout found no layer"):
            dropout(nn.Sequential(nn.Linear(4, 3)), p=0.25)
