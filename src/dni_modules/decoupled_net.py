import snntorch
import torch
from torch import nn

from dni_modules import (
    DNI,
    Conv2dDNIBuilder,
    Conv2dSynthGradBuilder,
    DNIBuilder,
    LazyLinearDNIBuilder,
    LinearDNIBuilder,
    LinearSynthGradBuilder,
    SynthGrad,
    SynthGradBuilder,
)


class DecoupledNet(nn.Module):
    """Generic Decoupled Net class - not to be used directly


    Parameters
    ----------
    dni_builder : DNIBuilder
        DNIBuilder instance used for building DNI layers
    synth_grad_builder : SynthGradBuilder
        SynthGradBuilder instance used for building SynthGrad modules
    num_hidden_dni : int, optional
        Number of hidden DNI layers, by default 2

    Raises
    ------
    ValueError
        Number of hidden DNI layers cannot be smaller than 1.
    """

    def __init__(
        self,
        dni_builder: DNIBuilder,
        synth_grad_builder: SynthGradBuilder,
        num_hidden_dni: int = 2,
    ):
        super().__init__()

        if num_hidden_dni < 1:
            raise ValueError(
                f"Number of hidden DNI layers cannot be smaller than 1: num_hidden_dni = {num_hidden_dni}"
            )
        self.dni_builder = dni_builder
        self.synth_grad_builder = synth_grad_builder
        self.num_hidden_dni = num_hidden_dni

        self.arch = nn.ModuleList()


class LinearDecoupledNet(DecoupledNet):
    """Creates a Decoupled Network consisting of linear DNIs and linear SynthGrad modules.

    Parameters
    ----------
    in_features : int
        Number of input features
    hidden_dni_features : int
        Number of features produced by hidden DNI layers
    out_features : int
        Number of output features
    dni_builder : LinearDNIBuilder
        LinearDNIBuilder instance used for building DNI layers
    synth_grad_builder : LinearSynthGradBuilder
        LinearSynthGrad instance used for building SynthGrad modules
    num_hidden_dni : int, optional
        Number of hidden DNI layers, by default 2
    target_injection : bool, optional
         If set to True, the target vector in one-hot encoded format is concatenated to the activation vector used as input for synthetic gradient modules. By default False.
    """

    def __init__(
        self,
        in_features: int,
        hidden_dni_features: int,
        out_features: int,
        dni_builder: LinearDNIBuilder,
        synth_grad_builder: LinearSynthGradBuilder,
        num_hidden_dni: int = 2,
        target_injection: bool = False,
    ):
        super().__init__(
            dni_builder=dni_builder,
            synth_grad_builder=synth_grad_builder,
            num_hidden_dni=num_hidden_dni,
        )

        self.in_features = in_features
        self.hidden_dni_features = hidden_dni_features
        self.out_features = out_features
        self.target_injection = target_injection

        # Set out_features for dni_builder
        self.dni_builder.out_features = self.hidden_dni_features

        # Set in_features and out_features for synth_grad_builder
        self.synth_grad_builder.in_features = (
            self.hidden_dni_features + self.out_features
            if self.target_injection
            else self.hidden_dni_features
        )
        self.synth_grad_builder.out_features = self.hidden_dni_features

        for i in range(self.num_hidden_dni):
            self.dni_builder.in_features = (
                self.in_features if i == 0 else self.hidden_dni_features
            )
            synth_grad = SynthGrad(self.synth_grad_builder) if i > 0 else None
            self.arch.append(
                nn.ModuleDict({"dni": DNI(self.dni_builder), "synth_grad": synth_grad})
            )

        # Set out_features for dni_builder and deactivate batch_norm
        self.dni_builder.in_features = self.hidden_dni_features
        self.dni_builder.out_features = self.out_features
        self.dni_builder.batch_norm = False

        self.arch.append(
            nn.ModuleDict(
                {
                    "dni": DNI(self.dni_builder),
                    "synth_grad": SynthGrad(self.synth_grad_builder),
                }
            )
        )

    # forward() function
    def forward(
        self,
        x: torch.Tensor,
        targets: torch.Tensor,
        lr: float,
        loss_fn,
        local_update: bool = False,
    ) -> tuple[
        dict[torch.Tensor], dict[torch.Tensor], dict[torch.Tensor], dict[torch.Tensor]
    ]:
        """Propagates input through all the DNI layers of the LinearDecoupledNet. If LinearDecoupledNet is in training mode, DNI and SynthGrad parameters are updated.

        Parameters
        ----------
        x : torch.Tensor
            Input tensor with shape :math:`(T, B, H_{in})`,
            where  :math:`T` is the number of time steps, :math:`B` is the batch size, :math:`H_{in}` is the number of input features.
        targets : torch.Tensor
            Label tensor with shape :math:`(B,)`:
        lr : float,
            Learning rate
        loss_fn :
            Output loss function
        local_update : bool, optional
            If set to True, DNI parameter updates are applied immediately after gradient computation. By default False.

        Returns
        -------
        Tuple consisting of four dict[torch.Tensor] dictionaries.
        The 1st dictionary (layer_out) consists of tensors with the outputs from hidden layer and final DNI layer. Their shape is :math:`(T, B, H)`, where :math:`T` is the number of time steps, :math:`B` is the batch size and :math:`H` is the number of the layer's neurons.
        The 2nd dictionary (layer_mem) consists of tensors with the membrane potential of a DNI layer's neurons. Their shape is the same as in the previous dictionary. The layer_mem dictionary is empty if non-spiking activations are used.
        The 3rd dictionary (layer_elig_eps) contains elig_eps tensors from DNI layers. If a Leaky activation is used, their shape is :math:`(T, B, H_{in})`, where :math:`H_{in}` is the number of the layer's input features. Otherwise, the layer_elig_eps dictionary is empty since no eligibility traces are used with non-spiking activations. An empty dictionary is also returned when the network is in evaluation mode.
        The 4th dictionary (synth_grad_out) contains the output tensors from synthetic gradient modules.  Their shape is the same as in the first dictionary. The synth_grad_out dictionary is empty if the network is in evaluation module.
        """

        T = x.shape[0]
        B = x.shape[1]
        x = torch.reshape(x, (T, B, -1))  # Reshape x to (T, B, H_{in}) shape

        synth_grad_loss_fn = nn.MSELoss(reduction="sum")

        y = nn.functional.one_hot(targets, num_classes=self.out_features).to(
            torch.float
        )

        # Create empty dictionaries for storing layer output, membrane potential,
        # elig_eps and synthetic gradient module output generated from each DNI and
        # corresponding synthetic gradient module at every timestep
        layer_out = {}
        layer_mem = {}
        layer_elig_eps = {}
        synth_grad_out = {}

        # Add an empty list to layer_out, layer_mem, layer_elig_eps and synth_grad_out dictionaries
        # for each DNI and synthetic gradient module.
        # Reset membrane potentials and initialize DNI elig_eps for Leaky activations.
        for layer_index, layer in enumerate(self.arch):
            layer_out[f"layer_{layer_index}"] = []

            if type(layer["dni"].activation) is snntorch.Leaky:
                layer["dni"].activation.reset_mem()
                assert torch.count_nonzero(layer["dni"].activation.mem) == 0

                layer["dni"].init_elig_eps(B)
                layer_mem[f"layer_{layer_index}"] = []

            if self.training:
                if type(layer["dni"].activation) is snntorch.Leaky:
                    layer_elig_eps[f"layer_{layer_index}"] = []
                synth_grad_out[f"layer_{layer_index}"] = []

        for t in range(T):
            z_l = self.arch[0]["dni"](x[t])

            if self.training:
                synth_delta_input = (
                    torch.hstack((z_l.detach().requires_grad_(True), y))
                    if self.target_injection
                    else z_l.detach().requires_grad_(True)
                )
                synth_delta_l = self.arch[1]["synth_grad"](
                    synth_delta_input
                )  # shape (B, hidden_dni_features)

                # Update DNI parameter gradients
                self.arch[0]["dni"].update_dni_param_grad(x[t], z_l, synth_delta_l)

                # Record synthetic gradient and elig_eps
                synth_grad_out["layer_0"].append(synth_delta_l.detach())
                if type(self.arch[0]["dni"].activation) is snntorch.Leaky:
                    layer_elig_eps["layer_0"].append(
                        self.arch[0]["dni"].elig_eps.detach()
                    )

                # Apply local parameter updates
                if local_update:
                    with torch.no_grad():
                        for param in self.arch[0]["dni"].net.parameters():
                            if param.grad is not None:
                                param.sub_(lr * param.grad)
                                param.grad.zero_()

            z_l = z_l.detach().requires_grad_(True)

            # Record layer output and membrane potential
            layer_out["layer_0"].append(z_l)
            if type(self.arch[0]["dni"].activation) is snntorch.Leaky:
                layer_mem["layer_0"].append(self.arch[0]["dni"].activation.mem)

            for layer_index in range(len(self.arch) - 1):
                # Compute z_{l+1}
                z_l_plus_1 = self.arch[layer_index + 1]["dni"](z_l)

                # Record layer output and membrane potential
                layer_out[f"layer_{layer_index + 1}"].append(z_l_plus_1.detach())
                if type(self.arch[layer_index + 1]["dni"].activation) is snntorch.Leaky:
                    layer_mem[f"layer_{layer_index + 1}"].append(
                        self.arch[layer_index + 1]["dni"].activation.mem
                    )

                if self.training:
                    if layer_index < len(self.arch) - 2:
                        synth_delta_input = (
                            torch.hstack((z_l_plus_1.detach().requires_grad_(True), y))
                            if self.target_injection
                            else z_l_plus_1.detach().requires_grad_(True)
                        )
                        synth_delta_l_plus_1 = self.arch[layer_index + 2]["synth_grad"](
                            synth_delta_input
                        )
                    else:
                        loss = loss_fn(z_l_plus_1, y)
                        synth_delta_l_plus_1 = torch.autograd.grad(
                            loss, z_l_plus_1, retain_graph=False
                        )[0]

                    # Update DNI parameter gradients
                    self.arch[layer_index + 1]["dni"].update_dni_param_grad(
                        z_l,
                        z_l_plus_1,
                        synth_delta_l_plus_1,
                    )

                    # Record synthetic gradient and elig_eps
                    synth_grad_out[f"layer_{layer_index + 1}"].append(
                        synth_delta_l_plus_1.detach()
                    )
                    if (
                        type(self.arch[layer_index + 1]["dni"].activation)
                        is snntorch.Leaky
                    ):
                        layer_elig_eps[f"layer_{layer_index + 1}"].append(
                            self.arch[layer_index + 1]["dni"].elig_eps.detach()
                        )

                    # Apply local parameter updates
                    if local_update:
                        with torch.no_grad():
                            for param in self.arch[layer_index + 1][
                                "dni"
                            ].net.parameters():
                                if param.grad is not None:
                                    param.sub_(lr * param.grad)
                                    param.grad.zero_()

                    delta_l = z_l.grad

                    loss_grad = synth_grad_loss_fn(synth_delta_l, delta_l)
                    loss_grad.backward(retain_graph=True)

                    # Apply local parameter updates
                    if local_update:
                        with torch.no_grad():
                            for param in self.arch[layer_index + 1][
                                "synth_grad"
                            ].parameters():
                                if param.grad is not None:
                                    param.sub_(lr * param.grad)
                                    param.grad.zero_()

                z_l = z_l_plus_1.detach().requires_grad_(True)
                if self.training:
                    synth_delta_l = synth_delta_l_plus_1

        # Apply torch.stack() to recorded DNI layer output and membrane potential.
        # If in training mode clear eligibility traces and apply torch.stack() to recorded elig_eps and synth gradient module outputs.
        for layer_index, layer in enumerate(self.arch):
            layer_out[f"layer_{layer_index}"] = torch.stack(
                layer_out[f"layer_{layer_index}"], dim=0
            )

            if type(layer["dni"].activation) is snntorch.Leaky:
                layer_mem[f"layer_{layer_index}"] = torch.stack(
                    layer_mem[f"layer_{layer_index}"], dim=0
                )

            if self.training:
                layer["dni"].clear_elig_eps()

                if type(layer["dni"].activation) is snntorch.Leaky:
                    layer_elig_eps[f"layer_{layer_index}"] = torch.stack(
                        layer_elig_eps[f"layer_{layer_index}"], dim=0
                    )

                synth_grad_out[f"layer_{layer_index}"] = torch.stack(
                    synth_grad_out[f"layer_{layer_index}"], dim=0
                )

        return layer_out, layer_mem, layer_elig_eps, synth_grad_out


class Conv2dDecoupledNet(DecoupledNet):
    """Creates a Decoupled Network consisting of Conv2d DNIs and Conv2d SynthGrad modules.

    Parameters
    ----------
    in_channels : int
        Number of channels in the input image
    hidden_dni_channels : int
        Number of channels in the tensors produced by hidden Conv2d DNIs
    out_features : int
        Number of output features
    dni_builder : Conv2dDNIBuilder
        Conv2dDNIBuilder instance used for building DNI layers
    synth_grad_builder : Conv2dSynthGradBuilder
        Conv2dSynthGradBuilder instance used for building SynthGrad layers
    num_hidden_dni : int, optional
        Number of hidden DNI layers, by default 2

    """

    def __init__(
        self,
        in_channels: int,
        hidden_dni_channels: int,
        out_features: int,
        dni_builder: Conv2dDNIBuilder,
        synth_grad_builder: Conv2dSynthGradBuilder,
        num_hidden_dni: int = 2,
    ):
        super().__init__(
            dni_builder=dni_builder,
            synth_grad_builder=synth_grad_builder,
            num_hidden_dni=num_hidden_dni,
        )

        self.in_channels = in_channels
        self.hidden_dni_channels = hidden_dni_channels
        self.out_features = out_features

        # Set out_channels for dni_builder
        self.dni_builder.out_channels = self.hidden_dni_channels

        # Set in_channels and out_channels for synth_grad_builder
        self.synth_grad_builder.in_channels = self.hidden_dni_channels
        self.synth_grad_builder.out_channels = self.hidden_dni_channels

        for i in range(self.num_hidden_dni):
            if i == 0:
                self.dni_builder.in_channels = self.in_channels
                self.dni_builder.pooling = nn.MaxPool2d
            else:
                self.dni_builder.in_channels = self.hidden_dni_channels
                self.dni_builder.pooling = nn.AvgPool2d

            synth_grad = SynthGrad(self.synth_grad_builder) if i > 0 else None
            self.arch.append(
                nn.ModuleDict({"dni": DNI(self.dni_builder), "synth_grad": synth_grad})
            )

        # Create a LazyLinearDNIBUilder
        lazy_dni_builder = LazyLinearDNIBuilder(
            out_features=self.out_features,
            bias=self.dni_builder.bias,
            activation_builder=self.dni_builder.activation_builder,
        )

        self.arch.append(
            nn.ModuleDict(
                {
                    "dni": DNI(lazy_dni_builder),
                    "synth_grad": SynthGrad(self.synth_grad_builder),
                }
            )
        )

    # forward() function
    def forward(self, x: torch.Tensor, targets: torch.Tensor, lr: float, loss_fn):
        """Propagates input through all the DNI layers of the Conv2dDecoupledNet. If Conv2dDecoupledNet is in training mode, DNI and SynthGrad parameters are updated

        Parameters
        ----------
        x : torch.Tensor
            Input tensor with shape :math:`(T, B, C_{in}, H, W)`,
            where :math:`T` is the number of time steps, :math:`B` is the batch size, :math:`H_{in}` is the number of input features, :math:`C_{in}` is the number of input channels and
            :math:`H` and :math:`W` are the input height and width.
        targets : torch.Tensor
            Label tensor with shape :math:`(B,)`:
        lr : float,
            Learning rate
        loss_fn :
            Output loss function

        Returns
        -------
        torch.Tensor
            Output tensor with shape :math:`(T, B, H_{out})`, where :math:`T` is the number of time steps, :math:`B` is the batch size, :math:`H_{out}` is the number of output features.
        """

        raise NotImplementedError(
            "forward() function for Conv2dDecoupledNet has not been implemented yet."
        )
