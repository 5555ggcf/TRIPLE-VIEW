import pickle
import math
import dgl
import torch
import numpy as np
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset
from torch.nn.parameter import Parameter

import warnings
warnings.filterwarnings("ignore")

# ==================== 全局配置 ====================

# Feature Path
Feature_Path = "./Feature/"
# Seed
SEED = 2020
np.random.seed(SEED)
torch.manual_seed(SEED)
if torch.cuda.is_available():
    torch.cuda.set_device(0)
    torch.cuda.manual_seed(SEED)

# model parameters
BASE_MODEL_TYPE = 'AGAT'         # 'AGAT' / 'GCN'
ADD_NODEFEATS = 'all'            # 'all' / 'atom_feats' / 'psepose_embedding' / 'no'
USE_EFEATS = True                # True/False
if BASE_MODEL_TYPE == 'GCN':
    USE_EFEATS = False
MAP_CUTOFF = 14
DIST_NORM = 15

# INPUT_DIM
if ADD_NODEFEATS == 'all':               # add atom features and psepose embedding
    INPUT_DIM = 54 + 7 + 1
elif ADD_NODEFEATS == 'atom_feats':      # only add atom features
    INPUT_DIM = 54 + 7
elif ADD_NODEFEATS == 'psepose_embedding':  # only add psepose embedding
    INPUT_DIM = 54 + 1
elif ADD_NODEFEATS == 'no':
    INPUT_DIM = 54

HIDDEN_DIM = 256     # hidden size of node features
LAYER = 8            # number of AGAT layers
DROPOUT = 0.1
ALPHA = 0.7
LAMBDA = 1.5

LEARNING_RATE = 1E-3
WEIGHT_DECAY = 0
BATCH_SIZE = 1
NUM_CLASSES = 2       # [not bind, bind]
NUMBER_EPOCHS = 38

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')


# ==================== 特征与图构建部分 ====================

def embedding(sequence_name):
    pssm_feature = np.load(Feature_Path + "pssm/" + sequence_name + '.npy')
    hmm_feature = np.load(Feature_Path + "hmm/" + sequence_name + '.npy')
    seq_embedding = np.concatenate([pssm_feature, hmm_feature], axis=1)
    return seq_embedding.astype(np.float32)


def get_dssp_features(sequence_name):
    dssp_feature = np.load(Feature_Path + "dssp/" + sequence_name + '.npy')
    return dssp_feature.astype(np.float32)


def get_res_atom_features(sequence_name):
    res_atom_feature = np.load(Feature_Path + "resAF/" + sequence_name + '.npy')
    return res_atom_feature.astype(np.float32)


def normalize(mx):
    rowsum = np.array(mx.sum(1))
    r_inv = (rowsum ** -0.5).flatten()
    r_inv[np.isinf(r_inv)] = 0
    r_mat_inv = np.diag(r_inv)
    result = r_mat_inv @ mx @ r_mat_inv
    return result


def cal_edges(sequence_name, radius=MAP_CUTOFF):
    """根据距离矩阵阈值得到边的 index 列表"""
    dist_matrix = np.load(Feature_Path + "distance_map_SC/" + sequence_name + ".npy")
    mask = ((dist_matrix >= 0) * (dist_matrix <= radius))
    adjacency_matrix = mask.astype(np.int32)
    radius_index_list = np.where(adjacency_matrix == 1)
    radius_index_list = [list(nodes) for nodes in radius_index_list]
    return radius_index_list


def load_graph(sequence_name):
    """构造并归一化邻接矩阵（目前 GCN 分支未使用）"""
    dismap = np.load(Feature_Path + "distance_map_SC/" + sequence_name + ".npy")
    mask = ((dismap >= 0) * (dismap <= MAP_CUTOFF))
    adjacency_matrix = mask.astype(np.int32)
    norm_matrix = normalize(adjacency_matrix.astype(np.float32))
    return norm_matrix


def graph_collate(samples):
    sequence_name, sequence, label, node_features, G, adj_matrix = map(list, zip(*samples))
    label = torch.Tensor(label)
    G_batch = dgl.batch(G)
    node_features = torch.cat(node_features)          # [B, N, F]
    adj_matrix = torch.Tensor(adj_matrix)            # [B, N, N]
    return sequence_name, sequence, label, node_features, G_batch, adj_matrix


class ProDataset(Dataset):
    """
    与你原来的 ProDataset 基本一致，只增加：
    - G.ndata['coord'] 保存 3D 坐标（psepos）
    - G.edata['raw_ex'] 保存原始边特征 (distance, cos)，供 Geo / motif 视角使用
    """
    def __init__(self, dataframe, radius=MAP_CUTOFF, dist=DIST_NORM,
                 psepos_path='./Feature/psepos/Train335_psepos_SC.pkl'):
        self.names = dataframe['ID'].values
        self.sequences = dataframe['sequence'].values
        self.labels = dataframe['label'].values
        self.residue_psepos = pickle.load(open(psepos_path, 'rb'))
        self.radius = radius
        self.dist = dist

    def __getitem__(self, index):
        sequence_name = self.names[index]
        sequence = self.sequences[index]
        label = np.array(self.labels[index])
        nodes_num = len(sequence)

        # 3D 坐标（中心残基平移到原点）
        pos = self.residue_psepos[sequence_name]          # [N, 3]
        reference_res_psepos = pos[0]
        pos = pos - reference_res_psepos
        pos = torch.from_numpy(pos).float()               # [N, 3]

        # 节点特征：PSSM + HMM + DSSP (+ resAF + psepose_embedding)
        sequence_embedding = embedding(sequence_name)
        structural_features = get_dssp_features(sequence_name)
        node_features = np.concatenate([sequence_embedding, structural_features], axis=1)
        node_features = torch.from_numpy(node_features)

        if ADD_NODEFEATS == 'all' or ADD_NODEFEATS == 'atom_feats':
            res_atom_features = get_res_atom_features(sequence_name)
            res_atom_features = torch.from_numpy(res_atom_features)
            node_features = torch.cat([node_features, res_atom_features], dim=-1)

        if ADD_NODEFEATS == 'all' or ADD_NODEFEATS == 'psepose_embedding':
            # 基于 psepos 的径向距离嵌入
            rad = torch.sqrt(torch.sum(pos * pos, dim=1)).unsqueeze(-1) / self.dist
            node_features = torch.cat([node_features, rad], dim=-1)

        # 边与边特征
        radius_index_list = cal_edges(sequence_name, MAP_CUTOFF)
        edge_feat = self.cal_edge_attr(radius_index_list, pos)   # [2, E, 1] -> [E,2] 后面处理

        G = dgl.DGLGraph()
        G.add_nodes(nodes_num)

        edge_feat = np.transpose(edge_feat, (1, 2, 0))   # [E,1,2]
        edge_feat = edge_feat.squeeze(1)                 # [E,2]
        edge_feat_tensor = torch.tensor(edge_feat, dtype=torch.float32)

        # 添加边
        self.add_edges_custom(G, radius_index_list, edge_feat_tensor)

        # 额外存 coord & raw_ex
        G.ndata['coord'] = pos                           # [N,3]
        G.edata['raw_ex'] = edge_feat_tensor.clone()     # 原始几何特征

        adj_matrix = load_graph(sequence_name)           # [N,N] (目前只为 GCN 预留)

        node_features = node_features.detach().numpy()
        node_features = node_features[np.newaxis, :, :]  # [1,N,F]
        node_features = torch.from_numpy(node_features).type(torch.FloatTensor)

        return sequence_name, sequence, label, node_features, G, adj_matrix

    def __len__(self):
        return len(self.labels)

    def cal_edge_attr(self, index_list, pos):
        pdist = nn.PairwiseDistance(p=2, keepdim=True)
        cossim = nn.CosineSimilarity(dim=1)

        distance = (pdist(pos[index_list[0]], pos[index_list[1]]) / self.radius).detach().numpy()
        cos = ((cossim(pos[index_list[0]], pos[index_list[1]]).unsqueeze(-1) + 1) / 2).detach().numpy()
        radius_attr_list = np.array([distance, cos])  # [2, E, 1]
        return radius_attr_list

    def add_edges_custom(self, G, radius_index_list, edge_features):
        src, dst = radius_index_list[1], radius_index_list[0]  # src=邻居, dst=中心
        if len(src) != len(dst):
            print('source and destination array should have been of the same length: src and dst:',
                  len(src), len(dst))
            raise Exception
        G.add_edges(src, dst)
        # ex 后面会被 AGAT 改写，这里先放一份
        G.edata['ex'] = edge_features


# ==================== 原始 AGAT 分支：Sequence View ====================

class AGATLayer(nn.Module):
    def __init__(self, nfeats_in_dim, nfeats_out_dim, edge_dim=2, use_efeats=USE_EFEATS):
        super(AGATLayer, self).__init__()
        self.use_efeats = use_efeats
        self.fc = nn.Linear(nfeats_in_dim, nfeats_out_dim, bias=False)
        if self.use_efeats:
            self.attn_fc = nn.Linear(2 * nfeats_out_dim + edge_dim, 1, bias=False)
            self.fc_edge_for_att_calc = nn.Linear(edge_dim, edge_dim, bias=False)
            self.fc_eFeatsDim_to_nFeatsDim = nn.Linear(edge_dim, nfeats_out_dim, bias=False)
        else:
            self.attn_fc = nn.Linear(2 * nfeats_out_dim, 1, bias=False)

        self.reset_parameters()

    def reset_parameters(self):
        gain = nn.init.calculate_gain('relu')
        nn.init.xavier_normal_(self.fc.weight, gain=gain)
        nn.init.xavier_normal_(self.attn_fc.weight, gain=gain)
        if self.use_efeats:
            nn.init.xavier_normal_(self.fc_edge_for_att_calc.weight, gain=gain)
            nn.init.xavier_normal_(self.fc_eFeatsDim_to_nFeatsDim.weight, gain=gain)

    def edge_attention(self, edges):
        if self.use_efeats:
            z2 = torch.cat([edges.src['z'], edges.dst['z'], edges.data['ex']], dim=1)
            a = self.attn_fc(z2)
        else:
            z2 = torch.cat([edges.src['z'], edges.dst['z']], dim=1)
            a = self.attn_fc(z2)

        if self.use_efeats:
            ez = self.fc_eFeatsDim_to_nFeatsDim(edges.data['ex'])
            return {'e': F.leaky_relu(a), 'ez': ez}
        else:
            return {'e': F.leaky_relu(a)}

    def message_func(self, edges):
        if self.use_efeats:
            return {'z': edges.src['z'], 'e': edges.data['e'], 'ez': edges.data['ez']}
        else:
            return {'z': edges.src['z'], 'e': edges.data['e']}

    def reduce_func(self, nodes):
        attn_w = F.softmax(nodes.mailbox['e'], dim=1)
        h = torch.sum(attn_w * nodes.mailbox['z'], dim=1)
        if self.use_efeats:
            h = h + torch.sum(attn_w * nodes.mailbox['ez'], dim=1)
        return {'h': h}

    def forward(self, g, h, e):
        z = self.fc(h)
        g.ndata['z'] = z
        if self.use_efeats:
            ex = self.fc_edge_for_att_calc(e)
            g.edata['ex'] = ex
        g.apply_edges(self.edge_attention)
        g.update_all(self.message_func, self.reduce_func)
        return g.ndata.pop('h')


class BaseModule(nn.Module):
    def __init__(self, in_features, out_features):
        super(BaseModule, self).__init__()
        self.AGAT = AGATLayer(in_features, out_features)
        self.in_features = 2 * in_features
        self.out_features = out_features
        self.weight = Parameter(torch.FloatTensor(self.in_features, self.out_features))
        self.reset_parameters()

    def reset_parameters(self):
        stdv = 1. / math.sqrt(self.out_features)
        self.weight.data.uniform_(-stdv, stdv)

    def forward(self, input, h0, lamda, alpha, l, adj_matrix=None, graph=None, efeats=None):
        theta = min(1, math.log(lamda / l + 1))
        if adj_matrix is not None:
            hi = torch.sparse.mm(adj_matrix, input)
        elif graph is not None and efeats is not None:
            hi = self.AGAT(graph, input, efeats)
        else:
            print('ERROR: adj_matrix, graph and efeats must not be None at the same time!')
            raise ValueError
        support = torch.cat([hi, h0], 1)
        r = (1 - alpha) * hi + alpha * h0
        output = theta * torch.mm(support, self.weight) + (1 - theta) * r
        output = output + input
        return output


class deepAGAT(nn.Module):
    """
    原始的 deepAGAT，这里我们把 nclass 设成 HIDDEN_DIM，
    用它作为 Sequence View 的 encoder。
    """
    def __init__(self, nlayers, nfeat, nhidden, nclass, dropout, lamda, alpha):
        super(deepAGAT, self).__init__()
        self.baseModules = nn.ModuleList()
        for _ in range(nlayers):
            self.baseModules.append(BaseModule(nhidden, nhidden))
        self.fcs = nn.ModuleList()
        self.fcs.append(nn.Linear(nfeat, nhidden))
        self.fcs.append(nn.Linear(nhidden, nclass))
        self.act_fn = nn.ReLU()
        self.dropout = dropout
        self.alpha = alpha
        self.lamda = lamda

    def forward(self, x, adj_matrix=None, graph=None, efeats=None):
        _layers = []
        x = F.dropout(x, self.dropout, training=self.training)
        layer_inner = self.act_fn(self.fcs[0](x))
        _layers.append(layer_inner)
        for i, baseMod in enumerate(self.baseModules):
            layer_inner = F.dropout(layer_inner, self.dropout, training=self.training)
            if graph is not None and efeats is not None:
                layer_inner = baseMod(input=layer_inner, h0=_layers[0],
                                      lamda=self.lamda, alpha=self.alpha, l=i + 1,
                                      graph=graph, efeats=efeats)
            elif adj_matrix is not None:
                layer_inner = baseMod(input=layer_inner, h0=_layers[0],
                                      lamda=self.lamda, alpha=self.alpha, l=i + 1,
                                      adj_matrix=adj_matrix)
            else:
                print('ERROR: adj_matrix, graph and efeats must not be None at the same time!')
                raise ValueError
            layer_inner = self.act_fn(layer_inner)
        layer_inner = F.dropout(layer_inner, self.dropout, training=self.training)
        layer_inner = self.fcs[-1](layer_inner)   # 输出维度 = nclass
        return layer_inner


# ==================== 轻量几何视图：EGNN ====================

def unsorted_segment_sum(data, segment_ids, num_segments):
    result_shape = (num_segments, data.size(1))
    result = data.new_full(result_shape, 0)
    segment_ids = segment_ids.unsqueeze(-1).expand(-1, data.size(1))
    result.scatter_add_(0, segment_ids, data)
    return result


def unsorted_segment_mean(data, segment_ids, num_segments):
    result_shape = (num_segments, data.size(1))
    segment_ids = segment_ids.unsqueeze(-1).expand(-1, data.size(1))
    result = data.new_full(result_shape, 0)
    count = data.new_full(result_shape, 0)
    result.scatter_add_(0, segment_ids, data)
    count.scatter_add_(0, segment_ids, torch.ones_like(data))
    return result / count.clamp(min=1)


class E_GCL(nn.Module):
    def __init__(self, input_nf, output_nf, hidden_nf,
                 edges_in_d=0, act_fn=nn.SiLU(), residual=True,
                 attention=False, normalize=False, coords_agg='mean', tanh=False):
        super(E_GCL, self).__init__()
        input_edge = input_nf * 2
        self.residual = residual
        self.attention = attention
        self.normalize = normalize
        self.coords_agg = coords_agg
        self.tanh = tanh
        self.epsilon = 1e-8
        edge_coords_nf = 1

        self.edge_mlp = nn.Sequential(
            nn.Linear(input_edge + edge_coords_nf + edges_in_d, hidden_nf),
            act_fn,
            nn.Linear(hidden_nf, hidden_nf),
            act_fn
        )

        self.node_mlp = nn.Sequential(
            nn.Linear(hidden_nf + input_nf, hidden_nf),
            act_fn,
            nn.Linear(hidden_nf, output_nf)
        )

        layer = nn.Linear(hidden_nf, 1, bias=False)
        torch.nn.init.xavier_uniform_(layer.weight, gain=0.001)

        coord_mlp = []
        coord_mlp.append(nn.Linear(hidden_nf, hidden_nf))
        coord_mlp.append(act_fn)
        coord_mlp.append(layer)
        if self.tanh:
            coord_mlp.append(nn.Tanh())
        self.coord_mlp = nn.Sequential(*coord_mlp)

        if self.attention:
            self.att_mlp = nn.Sequential(
                nn.Linear(hidden_nf, 1),
                nn.Sigmoid()
            )

    def edge_model(self, source, target, radial, edge_attr):
        if edge_attr is None:
            out = torch.cat([source, target, radial], dim=1)
        else:
            out = torch.cat([source, target, radial, edge_attr], dim=1)
        out = self.edge_mlp(out)
        if self.attention:
            att_val = self.att_mlp(out)
            out = out * att_val
        return out

    def node_model(self, x, edge_index, edge_attr, node_attr):
        row, col = edge_index
        agg = unsorted_segment_sum(edge_attr, row, num_segments=x.size(0))
        if node_attr is not None:
            agg = torch.cat([x, agg, node_attr], dim=1)
        else:
            agg = torch.cat([x, agg], dim=1)
        out = self.node_mlp(agg)
        if self.residual:
            out = x + out
        return out, agg

    def coord_model(self, coord, edge_index, coord_diff, edge_feat):
        row, col = edge_index
        trans = coord_diff * self.coord_mlp(edge_feat)
        if self.coords_agg == 'sum':
            agg = unsorted_segment_sum(trans, row, num_segments=coord.size(0))
        elif self.coords_agg == 'mean':
            agg = unsorted_segment_mean(trans, row, num_segments=coord.size(0))
        else:
            raise Exception('Wrong coords_agg parameter')
        coord = coord + agg
        return coord

    def coord2radial(self, edge_index, coord):
        row, col = edge_index
        coord_diff = coord[row] - coord[col]
        radial = torch.sum(coord_diff ** 2, 1).unsqueeze(1)

        if self.normalize:
            norm = torch.sqrt(radial).detach() + self.epsilon
            coord_diff = coord_diff / norm

        return radial, coord_diff

    def forward(self, h, edge_index, coord, edge_attr=None, node_attr=None):
        row, col = edge_index
        radial, coord_diff = self.coord2radial(edge_index, coord)

        edge_feat = self.edge_model(h[row], h[col], radial, edge_attr)
        coord = self.coord_model(coord, edge_index, coord_diff, edge_feat)
        h, agg = self.node_model(h, edge_index, edge_feat, node_attr)

        return h, coord, edge_attr


class EGNN(nn.Module):
    def __init__(self, in_node_nf, hidden_nf, out_node_nf,
                 in_edge_nf=0, device=device, act_fn=nn.SiLU(),
                 n_layers=3, residual=True, attention=True,
                 normalize=True, tanh=False):
        super(EGNN, self).__init__()
        self.hidden_nf = hidden_nf
        self.device = device
        self.n_layers = n_layers
        self.embedding_in = nn.Linear(in_node_nf, self.hidden_nf)
        self.embedding_out = nn.Linear(self.hidden_nf, out_node_nf)
        for i in range(0, n_layers):
            self.add_module(
                "gcl_%d" % i,
                E_GCL(self.hidden_nf, self.hidden_nf, self.hidden_nf,
                      edges_in_d=in_edge_nf, act_fn=act_fn,
                      residual=residual, attention=attention,
                      normalize=normalize, tanh=tanh)
            )
        self.to(self.device)

    def forward(self, h, x, edges, edge_attr=None):
        h = self.embedding_in(h)
        for i in range(0, self.n_layers):
            h, x, _ = self._modules["gcl_%d" % i](h, edges, x, edge_attr=edge_attr)
        h = self.embedding_out(h)
        return h


class GeoViewEncoder(nn.Module):
    """
    3D 几何视角：基于 EGNN 的轻量几何编码，
    使用 PSEPOS 坐标 + 图结构，edge_attr 这里可以设为 None。
    """
    def __init__(self, in_node_dim, hidden_dim, n_layers=3):
        super(GeoViewEncoder, self).__init__()
        self.egnn = EGNN(
            in_node_nf=in_node_dim,
            hidden_nf=hidden_dim,
            out_node_nf=hidden_dim,
            in_edge_nf=0,
            device=device,
            n_layers=n_layers,
            residual=True,
            attention=True,
            normalize=True,
            tanh=False
        )

    def forward(self, node_features, graph):
        """
        node_features: [B, N, F]
        graph: batched DGLGraph (含 coord)
        """
        x_flat = node_features.view(node_features.shape[0] * node_features.shape[1],
                                    node_features.shape[2])  # [N_tot, F]
        coord = graph.ndata['coord'].to(x_flat.device)         # [N_tot, 3]

        src, dst = graph.edges()                               # src: neighbor, dst: center
        # EGNN 里 row 是中心节点，col 是邻居
        edge_index = torch.stack([dst, src], dim=0).to(x_flat.device)  # [2, E]

        h_geo = self.egnn(h=x_flat, x=coord, edges=edge_index, edge_attr=None)  # [N_tot, H]
        return h_geo


# ==================== motif 视角：Local Motif Encoder ====================

class LocalMotifEncoder(nn.Module):
    """
    Motif 视角：
    - 先在残基图上做一次邻域聚合得到每个残基的局部上下文；
    - 引入 K 个可学习 motif 原型，对局部向量做 soft assignment；
    - motif 级别更新（这里简单用一个线性层）后，再回写到残基。
    """
    def __init__(self, dim, num_motifs=8, edge_dim=2):
        super(LocalMotifEncoder, self).__init__()
        self.num_motifs = num_motifs

        # 可学习 motif 原型 [K, d]
        self.motif_templates = nn.Parameter(torch.randn(num_motifs, dim))
        nn.init.xavier_uniform_(self.motif_templates)

        # 邻域编码器（残基 + 边特征）
        self.neighbor_enc = nn.Sequential(
            nn.Linear(dim + edge_dim, dim),
            nn.ReLU()
        )
        self.attn = nn.Linear(dim, 1)

        # motif 图内部的简单变换
        self.motif_proj = nn.Linear(dim, dim)

        self.norm = nn.LayerNorm(dim)

    def message_func(self, edges):
        msg = torch.cat([edges.src['h'], edges.data['ex']], dim=-1)
        msg = self.neighbor_enc(msg)
        return {'msg': msg, 'attn': self.attn(msg)}

    def reduce_func(self, nodes):
        attn = F.softmax(nodes.mailbox['attn'], dim=1)
        neigh = (attn * nodes.mailbox['msg']).sum(dim=1)
        return {'neigh': neigh}

    def forward(self, g, h, e_raw):
        """
        g: DGLGraph（batched）
        h: [N_tot, d]  sequence view 输出
        e_raw: [E_tot, edge_dim]  原始边特征 (distance, cos)
        """
        # 使用 local_var 确保对 ndata/edata 的修改只在本函数内部有效
        g = g.local_var()
        g.ndata['h'] = h
        g.edata['ex'] = e_raw

        # 先在残基图上做一次 attention 聚合，得到局部上下文向量 neigh
        g.update_all(self.message_func, self.reduce_func)
        neigh = g.ndata['neigh']          # [N_tot, d]

        # 与 motif 模板做相似度（cosine）
        neigh_norm = F.normalize(neigh, dim=-1)
        templ_norm = F.normalize(self.motif_templates, dim=-1)  # [K,d]
        scores = torch.matmul(neigh_norm, templ_norm.t())       # [N_tot, K]
        assign = F.softmax(scores, dim=-1)                      # α_{i,k}

        # motif 表征：加权聚合残基
        M = torch.matmul(assign.t(), h)                         # [K, d]
        M = self.motif_proj(M)                                  # motif 内部变换

        # motif 信息回写到残基
        h_motif = torch.matmul(assign, M)                       # [N_tot, d]
        h_motif = self.norm(h_motif + h)                        # 残差 + LN
        return h_motif


# ==================== 三视角融合模块 ====================

class ViewFusion(nn.Module):
    """
    对每个残基，将三视角特征拼接后，用 gate 自适应融合：
    h_final = g1 * h_seq + g2 * h_motif + g3 * h_geo
    """
    def __init__(self, hidden_dim):
        super(ViewFusion, self).__init__()
        self.gate = nn.Linear(hidden_dim * 3, 3)

    def forward(self, h_seq, h_motif, h_geo):
        h_cat = torch.cat([h_seq, h_motif, h_geo], dim=-1)  # [N_tot, 3d]
        g = torch.sigmoid(self.gate(h_cat))                 # [N_tot, 3]
        g = g / (g.sum(dim=-1, keepdim=True) + 1e-6)        # 归一化为权重
        h_final = (
            g[:, 0:1] * h_seq +
            g[:, 1:2] * h_motif +
            g[:, 2:3] * h_geo
        )
        return h_final


# ==================== 总模型：TriView-MotifGeo AGATPPIS ====================

class AGATPPIS(nn.Module):
    """
    最终模型：
    - Sequence View: deepAGAT（nclass=HIDDEN_DIM）得到 h_seq
    - Motif View: LocalMotifEncoder 得到 h_motif
    - Geo View: GeoViewEncoder(EGNN) 得到 h_geo
    - 三视角融合后接线性层做二分类
    """
    def __init__(self, nlayers, nfeat, nhidden, nclass, dropout, lamda, alpha):
        super(AGATPPIS, self).__init__()

        # 序列-拓扑视图 encoder（AGAT）
        self.seq_encoder = deepAGAT(
            nlayers=nlayers,
            nfeat=nfeat,
            nhidden=nhidden,
            nclass=nhidden,      # 输出维度就是 hidden_dim
            dropout=dropout,
            lamda=lamda,
            alpha=alpha
        )

        # motif 视图
        self.motif_encoder = LocalMotifEncoder(dim=nhidden, num_motifs=8, edge_dim=2)

        # 几何视图
        self.geo_encoder = GeoViewEncoder(in_node_dim=nfeat, hidden_dim=nhidden, n_layers=3)

        # 视角融合
        self.fusion = ViewFusion(hidden_dim=nhidden)

        # 最终分类层
        self.classifier = nn.Linear(nhidden, nclass)

        # 损失、优化器、学习率调度器
        self.criterion = nn.CrossEntropyLoss()
        self.optimizer = torch.optim.Adam(self.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
        self.scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            self.optimizer, mode='max', factor=0.6, patience=10, min_lr=1e-6
        )

    def forward(self, x, graph, adj_matrix):
        """
        x:      [B, N, F]  （DataLoader + graph_collate 输出）
        graph:  batched DGLGraph
        adj_matrix: [B, N, N] （目前仅 GCN 分支预留）
        """
        x = x.float()
        B, N, F_dim = x.shape
        x_flat = x.view(B * N, F_dim)   # [N_tot, F]

        # 1) Sequence View（AGAT）
        if BASE_MODEL_TYPE == 'GCN':
            # 如果真要用 GCN，需要将 adj_matrix 转成 sparse tensor，这里保持与原代码一致预留接口
            h_seq = self.seq_encoder(x=x_flat, adj_matrix=None)
        elif BASE_MODEL_TYPE == 'AGAT':
            # 使用 AGAT + 边特征
            efeats = graph.edata['ex']   # 注意：这是 AGAT 内部使用的 edge feats
            h_seq = self.seq_encoder(x=x_flat, graph=graph, efeats=efeats)
        else:
            raise ValueError('ERROR: The value of BASE_MODEL_TYPE is wrong!')

        # 2) Motif View：使用原始几何边特征 raw_ex
        e_raw = graph.edata['raw_ex'].to(h_seq.device)
        h_motif = self.motif_encoder(graph, h_seq, e_raw)

        # 3) Geo View：EGNN + coord
        h_geo = self.geo_encoder(x, graph)

        # 4) 三视角融合
        h_final = self.fusion(h_seq, h_motif, h_geo)

        # 5) 分类
        logits = self.classifier(h_final)    # [N_tot, nclass]
        return logits
