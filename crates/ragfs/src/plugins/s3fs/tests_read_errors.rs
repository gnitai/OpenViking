//! How a failed S3 read is reported: a missing object is `NotFound`, and any
//! other refusal stays an internal error.

use std::collections::HashMap;

use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::TcpListener;

use regex::Regex;

use super::client::S3Client;
use super::S3FileSystem;
use crate::core::{ConfigValue, Error, PluginConfig};

/// Settings for an S3 that answers every request with this status and error code.
async fn s3_answering(status: &'static str, code: &'static str) -> HashMap<String, ConfigValue> {
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let endpoint = format!("http://{}", listener.local_addr().unwrap());

    tokio::spawn(async move {
        while let Ok((mut socket, _)) = listener.accept().await {
            let mut request = [0u8; 8192];
            let _ = socket.read(&mut request).await;
            let body = format!("<Error><Code>{code}</Code><Message>{code}</Message></Error>");
            let response = format!(
                "HTTP/1.1 {status}\r\nContent-Type: application/xml\r\n\
                 Content-Length: {}\r\nConnection: close\r\n\r\n{body}",
                body.len()
            );
            let _ = socket.write_all(response.as_bytes()).await;
        }
    });

    let text = |v: &str| ConfigValue::String(v.to_string());
    HashMap::from([
        ("bucket".to_string(), text("test")),
        ("endpoint".to_string(), text(&endpoint)),
        ("access_key_id".to_string(), text("test")),
        ("secret_access_key".to_string(), text("test")),
    ])
}

async fn client_answered_with(status: &'static str, code: &'static str) -> S3Client {
    S3Client::new(&s3_answering(status, code).await).await.unwrap()
}

async fn filesystem_answered_with(status: &'static str, code: &'static str) -> S3FileSystem {
    let config = PluginConfig {
        name: "s3fs".to_string(),
        mount_path: "/s3".to_string(),
        params: s3_answering(status, code).await,
    };
    S3FileSystem::new(&config).await.unwrap()
}

#[tokio::test]
async fn test_reading_a_missing_object_is_not_found() {
    let client = client_answered_with("404 Not Found", "NoSuchKey").await;

    let full = client.get_object("dir/.overview.md").await.unwrap_err();
    assert!(matches!(full, Error::NotFound(_)), "got: {full:?}");

    let range = client.get_object_range("dir/.overview.md", 0, 10).await.unwrap_err();
    assert!(matches!(range, Error::NotFound(_)), "got: {range:?}");
}

#[tokio::test]
async fn test_other_read_failures_stay_internal() {
    for (status, code) in [("403 Forbidden", "AccessDenied"), ("404 Not Found", "NoSuchBucket")] {
        let client = client_answered_with(status, code).await;

        let error = client.get_object("dir/.overview.md").await.unwrap_err();
        assert!(matches!(error, Error::Internal(_)), "{code} got: {error:?}");
    }
}

#[tokio::test]
async fn test_grep_skips_a_file_deleted_since_the_listing() {
    // Lock files come and go while a folder is indexed.
    let fs = filesystem_answered_with("404 Not Found", "NoSuchKey").await;
    let listed = vec![("/dir/.path.ovlock".to_string(), 10)];

    let found = fs
        .grep_files_concurrent("/dir", listed, &Regex::new("x").unwrap(), None)
        .await
        .expect("a deleted file must not fail the whole search");
    assert_eq!(found.count, 0);
}

#[tokio::test]
async fn test_grep_still_reports_s3_failing() {
    let fs = filesystem_answered_with("403 Forbidden", "AccessDenied").await;
    let listed = vec![("/dir/a.md".to_string(), 10)];

    let error = fs
        .grep_files_concurrent("/dir", listed, &Regex::new("x").unwrap(), None)
        .await
        .err();
    assert!(matches!(error, Some(Error::Internal(_))), "got: {error:?}");
}
