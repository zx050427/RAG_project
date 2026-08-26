本目录保存改造前的旧版代码(仅作学习对照,不再运行)。

旧代码依赖的 langchain-community(0.4.2)已被官方宣布停维护(sunset),
且已从 conda 环境 hands_on 中卸载,因此这里的文件直接运行会报 ImportError。

如需恢复旧环境运行旧代码:
    pip install langchain-community==0.4.2 dashscope

新版代码入口:
    后端 API : app/main.py    (uvicorn app.main:app --reload --port 8000)
    前端 UI  : ui/app.py      (streamlit run ui/app.py)
