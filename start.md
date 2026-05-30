数据来源：csdn，博客圆，github，谷歌学术，小红书，youtube，bilibili，普通网页搜索，知乎


确定方向 --> Ai智能题制作计划 --> 全网数据爬取 --> 数据清洗 --> 小模型进行总结和文档编写 --> 向量模型 -->存入知识库 -> Ai调用知识库


目标作用：提供灵感，避坑指南，行业规范

定位：在不熟悉的领域进行vibe coding时可以快速了解一个方向，确定方向，可以快速制作自己需要的工具

具体使用场景：

用户： 我想要做一个量化投资系统

系统：制定方案，在全网搜索博客，搜索相关视频（提取字幕），文档（处理成文本），












https://github.com/ssfxx0923/lancedb 本地rag构建示例
https://github.com/ssfxx0923/crawl4ai 爬取内容示例
https://github.com/ssfxx0923/CloakBrowser Ai隐身浏览器
https://github.com/docling-project/docling 文档数据处理
https://github.com/ssfxx0923/bilibili-transcript b站视频字幕提取
youtube-transcript-api youtube视频字幕提取


这个是一个十分复杂的系统，他包括api调用，网路爬取，字幕提取，rag知识库构建，提示词工程，代理分配等复杂任务，要规范项目结构，当成大项目来做。





添加针对不同文件类型的处理方式；
普通html,markdowm，txt：数据清洗后使用llm进行分析整合成文档
视频：提取字幕，使用LLM根据理解将字幕整合成文档
PDF，Word，进行格式转换之后使用LLM转换为文档
最后的文档不是研究报告，他们是包含直接总结的知识的正式笔记，直接阐述某个原理，某个操作步骤，知识点的来源要做好记录。


本电脑没有部署LanceDB，他是怎么实现LanceDB的知识库功能的