# Git 常用命令总结（企业开发版）

---

## 一、首次配置（每台电脑只需一次）

### 1. 设置用户名

```bash
git config --global user.name "Wenjie Wang"
```

作用：
设置 Git 提交时显示的作者名字。

参数解释：

- git：Git 程序
- config：修改 Git 配置
- --global：全局生效（整台电脑）
- user.name：用户名
- "Wenjie Wang"：提交显示的名字（建议与 GitHub 一致）

---

### 2. 设置邮箱

```bash
git config --global user.email "你的GitHub邮箱"
```

例如：

```bash
git config --global user.email "example@gmail.com"
```

作用：

告诉 Git 以后所有提交属于哪个邮箱。

GitHub 会根据邮箱识别是不是你的贡献。

---

## 二、查看项目状态

```bash
git status
```

作用：

查看当前项目状态。

可以看到：

- 哪些文件修改了
- 哪些文件新增了
- 哪些文件准备提交
- 是否还有未提交内容

这是使用频率最高的命令之一。

---

## 三、添加文件

### 添加全部文件

```bash
git add .
```

作用：

把当前项目所有修改加入暂存区（Stage）。

参数解释：

- add：添加到暂存区
- .：当前目录所有文件

---

### 添加单个文件

```bash
git add README.md
```

作用：

只提交 README.md。

---

## 四、提交版本

```bash
git commit -m "Initial Project"
```

作用：

保存一个版本快照。

参数解释：

- commit：提交版本
- -m：message（提交说明）
- "Initial Project"：本次提交描述

以后建议：

```bash
git commit -m "Day11: Finish preprocessing"
```

这样的提交记录更规范。

---

## 五、查看提交历史

```bash
git log
```

作用：

查看所有历史版本。

常用：

```bash
git log --oneline
```

更简洁。

---

## 六、查看远程仓库

```bash
git remote -v
```

作用：

查看本地连接的是哪个 GitHub 仓库。

例如：

origin https://github.com/xxx/project.git

---

## 七、添加远程仓库（第一次连接）

```bash
git remote add origin 仓库地址
```

例如：

```bash
git remote add origin https://github.com/Moi-gilo/industrial-ai-platform.git
```

作用：

把本地项目连接到 GitHub。

参数解释：

- remote：远程仓库
- add：添加
- origin：默认远程仓库名字
- 仓库地址：GitHub 地址

---

## 八、修改默认分支名称

```bash
git branch -M main
```

作用：

把当前分支改成 main。

参数：

- branch：分支
- -M：强制修改名称
- main：新的分支名字

---

## 九、下载远程代码

```bash
git pull
```

作用：

下载 GitHub 最新代码。

第一次合并两个完全不同的仓库：

```bash
git pull origin main --allow-unrelated-histories
```

参数：

- pull：拉取
- origin：远程仓库
- main：主分支
- --allow-unrelated-histories：允许两个没有共同历史的仓库合并

今天我们就是因为这个参数才成功合并。

---

## 十、上传代码

第一次：

```bash
git push -u origin main
```

以后：

```bash
git push
```

即可。

参数：

- push：上传
- -u：建立跟踪关系
- origin：远程仓库
- main：主分支

以后 Git 就知道上传到哪里了。

---

## 十一、克隆别人项目

```bash
git clone 仓库地址
```

例如：

```bash
git clone https://github.com/xxx/project.git
```

作用：

下载整个项目到本地。

---

## 十二、查看当前分支

```bash
git branch
```

作用：

查看当前所在分支。

当前分支前面会有：

```
*
```

---

## 十三、.gitignore

作用：

告诉 Git 哪些文件不要上传。

例如：

```
venv/
__pycache__/
*.pyc
.idea/
.vscode/
```

一般用于忽略：

- Python缓存
- 虚拟环境
- IDE配置
- 临时文件

---

# 今天遇到的问题

## 1. Author identity unknown

原因：

没有设置用户名和邮箱。

解决：

```bash
git config --global user.name "Wenjie Wang"

git config --global user.email "你的GitHub邮箱"
```

---

## 2. non-fast-forward

原因：

GitHub 已经有提交，本地也有提交。

解决：

```bash
git pull origin main --allow-unrelated-histories
```

然后解决冲突。

---

## 3. Merge conflict

原因：

本地和 GitHub 同时修改了同一个文件。

解决：

删除冲突标记：

'<<<<<' current content of branch begins
'=====' 2 side contents separator line
'>>>>>' another content of branch ends

保存后：

```bash
git add .gitignore

git commit -m "Resolve merge conflict"

git push
```

---

# 企业开发每天流程

每天开发基本就是下面四步：

```bash
git status
```

↓

```bash
git add .
```

↓

```bash
git commit -m "今天完成了什么"
```

↓

```bash
git push
```

---

# 第一次创建项目完整流程

```bash
git init

git status

git add .

git commit -m "Initial Project"

git branch -M main

git remote add origin 仓库地址

git push -u origin main
```

以后每天只需要：

```bash
git status

git add .

git commit -m "今天完成内容"

git push
```

即可。
