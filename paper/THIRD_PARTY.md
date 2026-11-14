# Nguồn template Springer

`llncs.cls` và `splncs04.bst` là tài nguyên của Springer, không phải code do nhóm tự viết. Hai file được trích nguyên byte từ ZIP trên trang author resources, giữ nguyên thông báo và nội dung. `vendor_readme.txt` và `vendor_history.txt` giữ tài liệu kèm theo.

- Trang nguồn: https://link.springer.com/series/558/information-for-authors-and-editors
- ZIP nguồn: https://cms-resources.apps.public.k8s.springernature.io/springer-cms/rest/v1/content/27851904/data/LaTeX2e%20Proceedings%20Template%20ZIP
- Ngày lấy: 14/11/2026.
- Class header: **LLNCS DOCUMENT CLASS version 2.25 (03-Sep-2026)**.
- SHA256 `llncs.cls`: `04ec99046ad9867f6cd54ffd1ef8c47c767b327d1baec77536db0528cd492fa2`.
- SHA256 `splncs04.bst`: `f36c3a17e5304a692706359aafa9de709395a085e579eb47c027095aeaa35174`.

`main.tex`, bibliography và các bảng là nội dung scaffold của đề tài nhóm; không sao chép nội dung bài sample Springer. Preamble giữ class `runningheads`, T1 encoding và `newtxtext`/`newtxmath` theo sample v2.25. Không chỉnh geometry, font sizes hoặc margins.

Không áp dụng giấy phép tự đặt của nhóm lên file vendor; giữ attribution và tuân thủ điều kiện của nhà cung cấp khi sử dụng/phân phối. Có thể tải lại ZIP từ nguồn chính thức khi cần xác minh phiên bản.
