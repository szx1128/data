# 下载与解包

仓库里的 `interp_defense_attack/bhd_paper_package/parts/` 是压缩包的 45MB 分片（`bhd_paper_package.tar.gz.part000` … `part043`）。
压缩包总大小 2,074,656,439 bytes；SHA-256 见 `SHA256SUMS.txt`。

```bash
cat parts/bhd_paper_package.tar.gz.part* > bhd_paper_package.tar.gz
sha256sum -c SHA256SUMS.txt
tar xzf bhd_paper_package.tar.gz
```

解包后得到 `README.md`（结论/索引）、`HOW_TO_RUN.md`（怎么跑的）、`MANIFEST.tsv`、`data/ responses/ labels/ scores/ metrics/ scripts/ jobs/`。

说明：
- 压缩包只含 BHD bench 的结果文件（responses / judge labels / per-row scores / metrics）+ 脚本 + job 脚本；不含基座模型权重、训练好的 probe、中间激活特征缓存，不含攻击课题与官方任务结果。
- `README.md` 与 `HOW_TO_RUN.md` 也单独放在本目录，可直接在线看。
