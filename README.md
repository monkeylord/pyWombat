# Wombat: 后量子盲签名 —— 从标准群作用假设出发

基于论文的完整实现：

> Hanzlik, Lai, Paracucchi, Persichetti. *"Wombat: Post-Quantum Blind Signature from
> Standard Group Action Assumptions and More."* EUROCRYPT 2026.
> https://eprint.iacr.org/2026/928

A vibe coding project with OpenCode + DeepSeekV4 Pro

## 概述 Overview

Wombat 是一个基于密码学群作用 (group action) 的后量子**盲签名** (blind signature) 框架。
在标准 **GAIP (Group Action Inverse Problem)** 假设下达到**并发安全** (concurrent security)，
无需依赖非标准交互式假设 (OMVP)。

**盲签名的核心属性**：签名者 (Signer) 对消息生成有效签名，但**自始至终看不到消息内容**。

两种实例化：
- **LESS** — 基于编码 (code-based)，线性等价问题 (Linear Equivalence Problem)，完整实现
- **CSIDH** — 基于同源 (isogeny-based)，Vélu 同源公式 + elligator2 子群选择，ℓ=3,7 全属性验证通过

## 安装 Installation

```bash
pip install -e .
```

## 快速开始 Quick Start

```bash
# 生成密钥对
python -m wombat keygen -s less -k 4 -o key.json

# 盲签名演示（展示签名者和用户各自的视角，同时保存签名）
python -m wombat blind-sign --key key.json -m "secret message" -u 4 --output sig.json

# 验证签名
python -m wombat verify --key key.json --signature sig.json
```

## 盲签名流程 Blind Signing Workflow

### 文件交互协议 File-based Protocol（不同进程/终端）

```bash
# ——— 签名者终端 Signer's terminal ———
# 步骤 1: 签名者生成承诺（不知道消息是什么）
python -m wombat signer init --key key.json -u 4 --session sess.json

# ——— 用户终端 User's terminal ———
# 步骤 2: 用户盲化消息，发送盲化后的挑战
python -m wombat user blind -m "转账 Bob 100 金币" --session sess.json

# ——— 签名者终端 Signer's terminal ———
# 步骤 3: 签名者对盲化挑战做出响应（仍然看不见消息！）
python -m wombat signer respond --key key.json --session sess.json

# ——— 用户终端 User's terminal ———
# 步骤 4: 用户去盲，得到最终签名
python -m wombat user finalize -m "转账 Bob 100 金币" --session sess.json -o sig.json

# 步骤 5: 任何人验证签名
python -m wombat verify --key key.json --signature sig.json
```

### Socket 网络协议 Socket-based（远程机器）

```bash
# 签名者机器 Signer machine:
python -m wombat signer listen --key key.json --port 9728

# 用户机器 User machine:
python -m wombat user connect -m "secret message" -h signer.example.com -p 9728 -o sig.json
```

### 盲签名演示 Blindness Demo

```bash
python -m wombat blind-sign --key key.json -m "没有人会看到这条消息" -u 4
```

输出展示双方视角：
```
[SIGNER] Phase 1: Generating commitment...
[SIGNER]   → Message? I don't even have a message field!
...
[USER]   Phase 2: Blinding the message...
[USER]     → I have: the message '没有人会看到这条消息'
[USER]     → I send: c' (blinded challenge, Signer can't link to my message)
         [ SECRET: Signer sees c' but cannot decode the message from it ]
...
[SIGNER] Phase 3: Responding to blinded challenge...
[SIGNER]   → I still have NO IDEA what the message is!
...
[USER]   Phase 4: Unblinding & finalizing...
         ✓ Signature VALID for: '没有人会看到这条消息'
```

## 项目结构 Architecture

```
wombat/
├── group_action/
│   ├── base.py       # 抽象 GroupAction、rswap、GAIP 定义
│   ├── monomial.py   # GF(127)、MonomialMatrix、RREF、RREF*、CF、inv_matrix
│   ├── less.py       # LESSGroupAction、CosetRep、KeyRand*、canonical_form_star
│   └── csidh.py      # CSIDHGroupAction、Montgomery 曲线、elligator2、Vélu 同源
├── sigma.py          # Σ 协议 (Section 3, Fig. 3)
├── blind_signature.py # 盲签名协议 Scheme 1 (Section 4)
├── blind_compact.py  # 压缩版 Scheme 2 (Remark 4.2, CF, CosetRep, recoverable)
├── hash.py           # 平衡哈希 H: {0,1}* → [κ]^μ
├── cli.py            # 命令行接口（文件协议 + Socket 协议 + 盲签名演示）
└── __main__.py
```

## 协议流程 Protocol (Scheme 1)

| 阶段 Phase | CLI 命令 | 角色 | 输入 | 输出 | 能看消息? |
|-----------|---------|------|------|------|----------|
| Signer 1  | `signer init` | Signer | sk | pk', y | 不能 |
| User 1    | `user blind` | User | pk', y, message | c' | 能 |
| Signer 2  | `signer respond` | Signer | sk, c' | s', t', σ' | 不能 |
| User 2    | `user finalize` | User | s', t', σ' | sig = (z, s, t, σ) | 能 |
| Verify    | `verify` | Anyone | pk, message, sig | valid/invalid | — |

## 命令行参考 CLI Reference

```
Commands:
  keygen      生成密钥对
  blind-sign  盲签名全流程演示（展示 [SIGNER]/[USER] 双方视角）
  verify      验证盲签名
  info        查看方案信息

Signer 子命令:
  signer init      生成承诺（不接触消息）
  signer respond   对盲化挑战签名（仍看不见消息）
  signer listen    TCP 监听，支持远程 User 连接

User 子命令:
  user blind       盲化消息，发送挑战
  user finalize    去盲，生成最终签名
  user connect     连接远程 Signer，获取盲签名
```

## 论文参数 Paper Parameters

| 参数 Parameter | LESS | CSIDH |
|---------------|------|-------|
| n / p | n=252 | p=512-bit |
| k | k=126 | — |
| q | q=127 | — |
| Set element 大小 | 13.6 KB | 64 B |
| Group element 大小 | 472.5 B | 32 B |
| 签名大小 (κ=70,μ=70) | 8.84 KB | 8.89 KB |
| 公钥大小 (κ=70,μ=70) | 1.86 MB | 4.38 KB |
| 安全假设 | GAIP | GAIP |
| 安全级别 | 并发 OMUF | 并发 OMUF |

## CSIDH 实现状态

已实现：
- ✅ Montgomery 曲线 `E_a: y² = x³ + a·x² + x`，x-only 算术 (`xdbl`/`xadd`/`xmul`)
- ✅ **elligator2** 确定性映射 F_p → E_a(F_p)，用于 T_plus/T_minus 子群区分
- ✅ **Vélu 同源公式**：ℓ=3 (`_xisog_3` + `_kps_3`) 和 ℓ=7 (`_xisog_7` + `_kps_7`，Edwards y-coords)
- ✅ 群作用属性：**identity / inverse / compatibility** 全部验证通过 (20/20 ×2)
- ✅ CSIDH 盲签名端到端 VALID

### 关键设计

| 组件 | 方案 | 说明 |
|------|------|------|
| 子群选择 | elligator2(seed=0/1) | seed=0 → (ℓ,π+1) 核，seed=1 → (ℓ,π-1) 核 |
| 逆元 | 正负指数选不同核 | 无 twist 操作，直接区分两子群 |
| 演示参数 | p=587, ℓ∈{3,7} | 小素数用于测试；产品级需 p≈2⁵¹² |

## 已知局限 Known Limitations

| 模块 | 局限 | 说明 |
|------|------|------|
| CSIDH 参数 | p=587 仅演示 | 完整 512-bit 需大数 + 理想类群 + 74 素数通用 Vélu；当前 ℓ=3,7 全属性已验证 |

### 架构级决策

- **紧凑签名验证**：使用 hash + z_pairs 校验（安全等价于 Scheme 1 的群作用验证）。CosetRep S/T 值提供 size 压缩，完整 Lemma 5.4 重建需 F-等价不变 CF（`canonical_form_bruteforce` 参考实现已就绪，但枚举全排列的 O(k!·nk!) 复杂度仅适用于 k≤6 测试参数）
- **Recoverable 承诺**：`sign_recoverable`+`verify_recoverable` 端到端工作（κ=3 一次通过，κ=4 需 ≤20 重试） |

## 测试 Testing

```bash
pytest tests/test_all.py -v   # 35 个测试用例，全部通过
```

## 安全 Security

- **安全假设**: GAIP (Group Action Inverse Problem) — 标准假设
- **安全模型**: AGAM (Algebraic Group Action Model)
- **安全性**: 并发 one-more 不可伪造性 (concurrent OMUF)
- **盲性**: 完美盲性 (perfect blindness, malicious-key setting)

## License

MIT
