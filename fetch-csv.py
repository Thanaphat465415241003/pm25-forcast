import requests
import datetime as dt
import os
import time

BASE_URL = "https://pm25.gistda.or.th/rest/getPM25by24hrsProvinceAsCSV"

# headers/cookies จาก curl ของคุณ
HEADERS = {
    "accept": "application/json, text/plain, */*",
    "accept-language": "en-US,en;q=0.9,th;q=0.8",
    "referer": "https://pm25.gistda.or.th/download",
    "sec-ch-ua": '"Not;A=Brand";v="99", "Microsoft Edge";v="139", "Chromium";v="139"',
    "sec-ch-ua-mobile": "?0",
    "sec-ch-ua-platform": '"Windows"',
    "sec-fetch-dest": "empty",
    "sec-fetch-mode": "cors",
    "sec-fetch-site": "same-origin",
    "user-agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/139.0.0.0 Safari/537.36 Edg/139.0.0.0"
}

COOKIES = {
    "visid_incap_3197166": "/H3QzOsUSoC6rxWFqClsdpVemWgAAAAAQUIPAAAAAAAzvKPUhM9FOAwGa3qFseLp",
    "incap_ses_392_3197166": "BTypRwXO8lqP9BH4BapwBZVemWgAAAAAFRltZ0bOYnTaGDkZpHSyQg==",
    "_ga": "GA1.1.1206802511.1754881704",
    "incap_ses_368_3197166": "f9N7cuOprxI+g7s5JGYbBV3zmWgAAAAAnafEQIFhVuUveBr6jpqVvw==",
    "incap_ses_391_3197166": "4NVoIt+DyRyU/VgRhRxtBWnzmWgAAAAA4U5A/tnFIwihQa+IDlhRJw==",
    "incap_ses_390_3197166": "yNfSXCeC2Qh5Gv9qBo9pBXOdmmgAAAAA8AgncmAnuPi61NEW6ciptA==",
    "_ga_JG5XSQRQ40": "GS2.1.s1754963315$o5$g1$t1754963943$j59$l0$h0",
    "nlbi_3197166": "BLvgDIlZxU7lXx7EZkeLqQAAAACxaXC8J4ijn92fQgMKQ7FM"
}

def download_pm25_range(start="2024-01-01", end="2025-08-09", province_id=14,
                        out_dir="pm25_csv_id10", timeout=120, pause_sec=0.4):
    os.makedirs(out_dir, exist_ok=True)
    d0 = dt.date.fromisoformat(start)
    d1 = dt.date.fromisoformat(end)
    cur = d0
    s_ok, s_err = 0, 0

    while cur <= d1:
        date_str = cur.isoformat()
        params = {"dt1": date_str, "id": province_id}
        try:
            r = requests.get(BASE_URL, params=params,
                              timeout=timeout)
            r.raise_for_status()
            fp = os.path.join(out_dir, f"{date_str}.csv")
            with open(fp, "wb") as f:
                f.write(r.content)
            print(f"✅ {date_str} -> {fp}")
            s_ok += 1
        except requests.RequestException as e:
            print(f"❌ {date_str} : {e}")
            s_err += 1
        cur += dt.timedelta(days=1)
        time.sleep(pause_sec)  # กัน rate-limit เล็กน้อย

    print(f"Done. OK={s_ok}, ERR={s_err}, dir={out_dir}")

# ใช้งาน
download_pm25_range(start="2025-08-19", end="2025-08-23", province_id=50,
                    out_dir="pm25_csv_id50")
