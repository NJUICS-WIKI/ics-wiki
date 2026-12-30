# 课程概览

授课老师为曹培睿老师。

## 26 秋季情况

本学期课程相比往年似乎有较大变化。

本学期课程为论文阅读，共涉及 5 篇论文，均有公开仓库（见下）。课堂为自主阅读论文，也可以向老师询问求助。到课人数较少，有考勤但似乎只用于给到课的同学加 bonus。

| 论文 | 会议 | 主题 | 代码 |
| :--- | :--- | :--- | :--- |
| Geminet | NSDI'26 | 拓扑变化下的轻量级流量工程 | [Geminet/Geminet](https://github.com/Geminet/Geminet) |
| OSCAR | NSDI'26 | 数据中心拥塞控制 | [NASA-NJU/OSCAR](https://github.com/NASA-NJU/OSCAR) |
| PrioPlus | EuroSys'25 | 数据中心拥塞控制中的虚拟优先级 | [NASA-NJU/PrioPlus](https://github.com/NASA-NJU/PrioPlus) |
| FIGRET | SIGCOMM'24 | 细粒度鲁棒流量工程 | [FIGRET/figret](https://github.com/FIGRET/figret) |
| ConWeave | SIGCOMM'23 | RDMA 负载均衡与网内重排序 | [conweave-project/conweave-ns3](https://github.com/conweave-project/conweave-ns3) |

课程要求选择其中两篇顶会论文写 Research Report，并选一篇进行汇报。

### Research Report 要求

每篇 Research Report 需回答以下问题：

1. 研究的问题是什么？
2. 为什么这个问题重要？
3. 为什么这个问题难？
4. 现有方法为什么没有彻底解决？
5. 该论文研究哪一个具体问题？
6. 论文动机是什么？思考作者是在哪些动机的推动下想到方案的。
7. 该论文的方案核心思路或实现是什么样的？
8. 该论文 Evaluation 评估了哪些指标，为什么要评估这些指标？
9. 最终得到什么结论？
10. 还有哪些场景、Workload、实验设定下该论文的方案会面临问题，你如何解决？

其中一篇 Research Report 要求复现论文中的实验结果，包含 Evaluation 中不同指标的结果，并找到至少一种场景下该论文效果不是最优。