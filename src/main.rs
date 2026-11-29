//! open-audio-sr: AudioSR(実在する帯域拡張AIモデル)をRPoem(`open-runo-poem-compat`)上で
//! HTTP APIとして提供する。他プロジェクトから同一プロセス内のライブラリ呼び出し(`open_audio_sr::super_resolve_file`)
//! でも、ネットワーク越しのHTTP呼び出しでも使えるように、両方とも同じ関数を経由する。
//!
//! - `POST /open_audio_sr.AudioSr/SuperResolve`(Connect、本文JSON。`audio_base64`など)→ 帯域拡張後WAVをbase64で返す
//! - `POST /open_audio_sr.AudioSr/Health` / `GET /healthz`(Python venv・推論スクリプトの確認)
//! 旧 `/v1/super_resolve`・`/v1/health`(REST)は削除済み(404)。

use std::path::PathBuf;
use std::sync::Arc;

use http_body_util::{BodyExt, Limited};
use open_runo_poem_compat::hyper_compat::{fixed_body, json_response};
use open_runo_poem_compat::{get, handler_fn, post, Request, Response, Route, Server, StatusCode, TcpListener};
use serde_json::json;

use open_audio_sr::{super_resolve_file, SrOptions};

struct Ctx {
    tmp_dir: PathBuf,
}

fn err_json(status: StatusCode, msg: impl Into<String>) -> Response {
    json_response(status, &json!({ "error": msg.into() }))
}

fn parse_query(req: &Request) -> std::collections::HashMap<String, String> {
    let mut map = std::collections::HashMap::new();
    if let Some(q) = req.uri().query() {
        for pair in q.split('&') {
            if let Some((k, v)) = pair.split_once('=') {
                map.insert(k.to_string(), v.to_string());
            }
        }
    }
    map
}

fn app(ctx: Arc<Ctx>) -> Route {
    let c1 = ctx.clone();
    Route::new()
        .at("/healthz", get(handler_fn(|_r, _p| async { json_response(StatusCode::OK, &json!({ "ok": true })) })))
        // Connect の単純呼び出し(Versionless、REST全廃方針): `POST /open_audio_sr.AudioSr/Health`
        .at(
            "/open_audio_sr.AudioSr/Health",
            post(handler_fn(|_r, _p| async {
                json_response(StatusCode::OK, &json!({ "available": open_audio_sr::is_available() }))
            })),
        )
        // `POST /open_audio_sr.AudioSr/SuperResolve`(本文はJSON):
        // {"audio_base64": "...", "guidance_scale": 3.5, "ddim_steps": 10, "seed": 42, "model": "basic"}
        // → {"audio_base64": "<帯域拡張後WAV 48kHz>", "content_type": "audio/wav"}
        .at(
            "/open_audio_sr.AudioSr/SuperResolve",
            post(handler_fn(move |req: Request, _p| {
                let ctx = c1.clone();
                async move {
                    // 64MB上限(base64で約48MBの音声)。それ以上は別途チャンク分割が必要で現状のスコープ外。
                    let Ok(body) = Limited::new(req.into_body(), 64 << 20).collect().await else {
                        return err_json(StatusCode::PAYLOAD_TOO_LARGE, "音声が大きすぎます(上限64MB)");
                    };
                    let Ok(j) = serde_json::from_slice::<serde_json::Value>(&body.to_bytes()) else {
                        return err_json(StatusCode::BAD_REQUEST, "本文はJSONで指定してください");
                    };
                    let Some(b64) = j.get("audio_base64").and_then(|v| v.as_str()) else {
                        return err_json(StatusCode::BAD_REQUEST, "audio_base64 がありません");
                    };
                    let Some(bytes) = b64_decode(b64) else {
                        return err_json(StatusCode::BAD_REQUEST, "audio_base64 を復号できません");
                    };
                    if bytes.is_empty() {
                        return err_json(StatusCode::BAD_REQUEST, "音声データが空です");
                    }
                    let opts = SrOptions {
                        guidance_scale: j.get("guidance_scale").and_then(|v| v.as_f64()).map(|v| v as f32).unwrap_or(3.5),
                        ddim_steps: j.get("ddim_steps").and_then(|v| v.as_u64()).map(|v| v as u32).unwrap_or(10),
                        seed: j.get("seed").and_then(|v| v.as_i64()).unwrap_or(42),
                        model_name: j.get("model").and_then(|v| v.as_str()).unwrap_or("basic").to_string(),
                    };
                    let id = uuid_like();
                    let input = ctx.tmp_dir.join(format!("{id}_in.wav"));
                    let output = ctx.tmp_dir.join(format!("{id}_out.wav"));
                    if let Err(e) = std::fs::write(&input, &bytes) {
                        return err_json(StatusCode::INTERNAL_SERVER_ERROR, format!("一時ファイルへ書き込めません: {e}"));
                    }
                    let input_for_task = input.clone();
                    let output_for_task = output.clone();
                    let result = tokio::task::spawn_blocking(move || super_resolve_file(&input_for_task, &output_for_task, &opts)).await;
                    let _ = std::fs::remove_file(&input);
                    match result {
                        Ok(Ok(())) => match std::fs::read(&output) {
                            Ok(wav) => {
                                let _ = std::fs::remove_file(&output);
                                json_response(StatusCode::OK, &json!({ "audio_base64": b64_encode(&wav), "content_type": "audio/wav" }))
                            }
                            Err(e) => err_json(StatusCode::INTERNAL_SERVER_ERROR, format!("出力を読めません: {e}")),
                        },
                        Ok(Err(e)) => err_json(StatusCode::INTERNAL_SERVER_ERROR, e.to_string()),
                        Err(e) => err_json(StatusCode::INTERNAL_SERVER_ERROR, format!("推論タスクが異常終了しました: {e}")),
                    }
                }
            })),
        )
}

const B64: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";

fn b64_encode(d: &[u8]) -> String {
    let mut o = String::with_capacity(d.len().div_ceil(3) * 4);
    for c in d.chunks(3) {
        let n = (c[0] as u32) << 16 | (*c.get(1).unwrap_or(&0) as u32) << 8 | *c.get(2).unwrap_or(&0) as u32;
        o.push(B64[(n >> 18) as usize & 63] as char);
        o.push(B64[(n >> 12) as usize & 63] as char);
        o.push(if c.len() > 1 { B64[(n >> 6) as usize & 63] as char } else { '=' });
        o.push(if c.len() > 2 { B64[n as usize & 63] as char } else { '=' });
    }
    o
}

fn b64_decode(s: &str) -> Option<Vec<u8>> {
    let mut o = Vec::with_capacity(s.len() / 4 * 3);
    let (mut acc, mut bits) = (0u32, 0);
    for ch in s.bytes().filter(|b| !b.is_ascii_whitespace() && *b != b'=') {
        let v = B64.iter().position(|&x| x == ch)? as u32;
        acc = acc << 6 | v;
        bits += 6;
        if bits >= 8 {
            bits -= 8;
            o.push((acc >> bits) as u8);
            acc &= (1 << bits) - 1;
        }
    }
    Some(o)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn b64_roundtrip() {
        for n in 0..10usize {
            let d: Vec<u8> = (0..n as u8).collect();
            assert_eq!(b64_decode(&b64_encode(&d)).unwrap(), d);
        }
        assert_eq!(b64_encode(b"Man"), "TWFu");
    }
}

/// 依存を増やさないための簡易な一意名(プロセスID+単調増加カウンタ)。UUIDの代わり。
fn uuid_like() -> String {
    use std::sync::atomic::{AtomicU64, Ordering};
    static N: AtomicU64 = AtomicU64::new(0);
    format!("{}_{}", std::process::id(), N.fetch_add(1, Ordering::Relaxed))
}

#[tokio::main]
async fn main() -> std::io::Result<()> {
    let bind: std::net::SocketAddr = std::env::var("OPEN_AUDIO_SR_BIND").unwrap_or_else(|_| "127.0.0.1:4620".into()).parse().expect("OPEN_AUDIO_SR_BIND は ホスト:ポート 形式で指定してください");
    let tmp_dir = std::env::temp_dir().join("open_audio_sr");
    std::fs::create_dir_all(&tmp_dir)?;
    if !open_audio_sr::is_available() {
        eprintln!("open-audio-sr: 警告: Python venv または python/infer.py が見つかりません。README.mdのセットアップ手順を確認してください。");
    }
    let ctx = Arc::new(Ctx { tmp_dir });
    let (addr, handle) = Server::new(TcpListener::bind(bind)).run(app(ctx)).await?;
    println!("open-audio-sr: http://{addr}/ で待受中(POST /open_audio_sr.AudioSr/SuperResolve)");
    tokio::select! {
        _ = handle => {}
        _ = tokio::signal::ctrl_c() => println!("open-audio-sr: 終了します"),
    }
    Ok(())
}
