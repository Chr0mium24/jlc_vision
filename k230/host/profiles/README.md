放置打靶配置 JSON。

`jlc-k230-tui` 的 `t` 菜单会列出这里的 `*.json` 文件，并把它们覆盖到当前
`k230_config.json` 上后直接启动 `lower-outline` 打靶。

实际配置文件会被 git 忽略。可以从 `fixed-1.example.json` 复制：

```bash
cp profiles/fixed-1.example.json profiles/fixed-1.json
```

常用覆盖项：

- `triangle_direction`: `up`, `down`, `left`, `right`
- `calib_mode`: 推荐 `three-point`
- `calib_src_points`: 三个源中心点，格式 `x,y;x,y;x,y`
- `calib_dst_points`: 三个实际发送点，格式同上
- `aim_offset_x`, `aim_offset_y`
- `lower_gap_ratio`
- `laser_enabled`, `laser_pin`, `laser_active_high`, `laser_cycle_only`
- `wait_start_button`, `start_button_pin`, `start_button_active_low`, `start_button_debounce_ms`
- `target_settle_ms`
- `search_while_unlocked`, `search_x`, `search_y`
