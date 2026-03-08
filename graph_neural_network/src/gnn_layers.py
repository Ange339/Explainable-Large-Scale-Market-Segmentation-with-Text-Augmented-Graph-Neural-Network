import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GCNConv, SAGEConv, GATConv, to_hetero, BatchNorm, Linear, Sequential
from abc import ABC, abstractmethod




class GNNLayer(nn.Module, ABC):
    def __init__(self, 
                 in_channels, 
                 out_channels,
                 batch_norm=False, 
                 skip_connection=None,
                 dropout=0.0, 
                 heads=1, 
                 is_final_layer=False,
                 activation=F.leaky_relu):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.batch_norm_flag = batch_norm
        self.skip_connection = skip_connection
        self.dropout = dropout
        self.heads = heads
        self.is_final_layer = is_final_layer
        self.activation = activation

        # Build convolution
        self.conv, conv_out_dim = self._build_conv(in_channels, out_channels, heads, dropout)

        # If multiple heads and GATConv → fuse into out_channels
        self.fuse_linear = Linear(-1, out_channels) if heads > 1 and isinstance(self.conv, GATConv) else None

        # BatchNorm (optional)
        self.batch_norm = BatchNorm(conv_out_dim) if batch_norm else None

        # Skip connection (optional)
        self.skip_linear = Linear(-1, conv_out_dim) if skip_connection else None

        # # Store actual output dim (important for GAT with multiple heads)
        # self.final_output_dim = conv_out_dim

    @abstractmethod
    def _build_conv(self, in_channels, out_channels, heads, dropout):
        """Return (conv_layer, output_dim). Must be implemented by subclasses."""
        pass

    def forward(self, x, edge_index):
        # Residual path
        x_res = x if self.skip_linear else None

        # Graph convolution
        x = self.conv(x, edge_index)

        # If multiple heads → fuse into out_channels
        if self.fuse_linear:
            x = self.fuse_linear(x)            
        
        # Skip connection
        if self.skip_connection == 'sum':
            x = x + self.skip_linear(x_res)
        elif self.skip_connection == "concat":
            x = torch.cat([x, self.skip_linear(x_res)], dim=-1)

        # If last layer → return raw output
        if self.is_final_layer:
            return x

        # BatchNorm
        if self.batch_norm:
            x = self.batch_norm(x)

        # Activation
        if self.activation:
            x = self.activation(x)

        # Dropout
        x = F.dropout(x, p=self.dropout, training=self.training)
        return x


class SageLayer(GNNLayer):
    def _build_conv(self, in_channels, out_channels, heads, dropout):
        conv = SAGEConv(in_channels, out_channels)
        return conv, out_channels


class GATLayer(GNNLayer):
    def _build_conv(self, in_channels, out_channels, heads, dropout):
        # Use concat=True → output dim = heads * out_channels
        gat_conv = GATConv(in_channels, out_channels,
                           heads=heads, concat=True,
                           add_self_loops=False, dropout=dropout)

        return gat_conv, out_channels
