# Bảng tin môi trường

Frontend gọi `GET /api/v1/news/environment`. API trả `latest_items` (tối đa 10 bài mới), `older_items` (tối đa 15 bài trong lịch sử), `updated_at`, `refresh_after_seconds`, `partial_failure` và `available`. Nút làm mới gọi cùng endpoint với `refresh=true`; backend giới hạn tần suất yêu cầu này.

Backend đọc RSS từ các nguồn tin, lọc bài liên quan rác thải/chất thải, giữ URL bài gốc và cache tại `backend/data/environment_news.json`. Chu kỳ làm mới mặc định là 24 giờ; bài lưu tối đa 90 ngày. Khi nguồn tạm lỗi, cache có thể tiếp tục phục vụ nội dung cũ và API đánh dấu trạng thái lỗi một phần.

File cache là dữ liệu vận hành, không phải kết quả đánh giá model. Mỗi bài cần URL tới nguồn gốc; ảnh minh họa có thể thiếu. Xem `backend/environment_news.py` để biết nguồn và bộ lọc đang dùng.
