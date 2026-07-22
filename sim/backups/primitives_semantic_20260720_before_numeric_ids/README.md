# 原语语义备份与编号反查

此目录保存数字编号迁移前的三份原语定义、197 个头耳 BVH 片段和 25 个
连续 Lottie 片段。

编号作用域是轨道内部：`head/004`、`ears/004`、`base/004` 和
`expression/004` 是四个不同原语。反查时必须同时使用轨道名和三位编号。

- `numeric_id_mapping.json`：程序读取；按轨道提供当前编号、原语语义 ID、
  中文语义值和当前资产定位规则。
- `numeric_id_mapping.csv`：人工快速搜索；每行对应一个独立原语。
- `action_primitives.json`、`base_motion_primitives.json`、
  `expression_primitives.json`：编号前的完整语义定义。
- `motion_primitives/`、`expression_primitives/`：编号前的生成资产与索引。

例如查找头部轨道 `004`：

```bash
rg '^head,004,' numeric_id_mapping.csv
```

查询结果为 `head_nod / 点头`。当前编号 BVH 可在
`../../assets/motion_primitives/<action>/head/` 中按文件名里的 `004` 定位。
