#!/usr/bin/env python3
"""
Standard Review Agent - New Harness Architecture
============================================

这是重构后的入口文件，采用 Harness 架构设计：

架构：
┌─────────────────────────────────────────────┐
│                  Agent                     │
│  (决策者 - 决定做什么)                  │
├─────────────────────────────────────────────┤
│              Core Layer                    │
│  (工具层 - 提供能力)                   │
│  - read_file: 读文件                    │
│  - write_file: 写文件                    │
│  - call_agent: 调用其他 AI                │
├─────────────────────────────────────────────┤
│            Infrastructure Layer           │
│  (基础设施层)                              │
│  - docx_parser: 文档解析                  │
├─────────────────────────────────────────────┤
│              Skills Layer                │
│  (规则层 - 告诉 AI 如何审查)           │
│  - 01_essential_elements.md             │
│  - 02_structure_numbering.md            │
│  - ...                                   │
└─────────────────────────────────────────────┘

设计理念：
- 代码只提供能力，不决定流程
- AI 是决策者，代码是执行者
- 极简、透明、可扩展

对比旧架构（s01_agent_loop.py）：
- 旧架构：硬编码 14 个工具，硬编码工作流程
- 新架构：4 个基础能力，AI 自己组合使用

运行方式：
python src/agent.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from core.agent import main

if __name__ == "__main__":
    main()
