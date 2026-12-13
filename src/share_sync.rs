//! Newest-wins synchronization through a shared backup folder.
//!
//! The idea is that several PCs point their backup folder at the same location
//! (e.g. a network share like `\\NAS\Games\ludusavi`). For each game we compare
//! the newest live save file on this PC with the newest file in the latest
//! backup on the share, then either back up (local is newer) or restore
//! (share is newer). Nothing happens when both sides already match.
//!
//! Before a restore overwrites any local file, that file is copied to
//! `<config dir>/sync-safety/<game>/<timestamp>/` so it can be recovered.

use std::{
    collections::HashMap,
    sync::atomic::{AtomicBool, Ordering},
};

use rayon::prelude::*;

use crate::{
    prelude::{Error, StrictPath, app_dir},
    resource::{config::Config, manifest::Manifest},
    scan::{
        BackupId, Launchers, ScanChange, ScanInfo, ScanKind, SteamShortcuts, TitleFinder,
        layout::{BackupLayout, escape_folder_name},
        prepare_backup_target, scan_game_for_backup, semantic,
    },
};

/// Timestamps within this window are treated as equal.
/// Zip archives only store modification times with 2-second precision.
const TOLERANCE_SECONDS: i64 = 2;

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum SyncAction {
    /// Local data matches the latest backup on the share.
    InSync,
    /// Local data is newer, so it will be backed up to the share.
    BackUp,
    /// The share is newer, so it will be restored to this PC.
    Restore,
    /// Both sides differ but have effectively the same timestamp,
    /// so we can't tell which one to keep.
    Conflict,
}

impl SyncAction {
    pub fn label(&self) -> &'static str {
        match self {
            Self::InSync => "In sync",
            Self::BackUp => "Local is newer -> back up to share",
            Self::Restore => "Share is newer -> restore to this PC",
            Self::Conflict => "Conflict (same time, different content) -> skipped",
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SyncStatus {
    /// Preview only: this is what would happen.
    Planned,
    /// The action was carried out (or nothing needed doing).
    Done,
    Skipped(String),
    Failed(String),
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SyncOutcome {
    pub game: String,
    pub action: SyncAction,
    pub local_newest: Option<chrono::DateTime<chrono::Utc>>,
    pub shared_newest: Option<chrono::DateTime<chrono::Utc>>,
    pub status: SyncStatus,
    /// Where overwritten local files were preserved before a restore.
    pub safety_copy: Option<StrictPath>,
}

impl SyncOutcome {
    pub fn needs_work(&self) -> bool {
        matches!(self.action, SyncAction::BackUp | SyncAction::Restore) && self.status == SyncStatus::Planned
    }

    pub fn describe(&self) -> String {
        let fmt = |x: &Option<chrono::DateTime<chrono::Utc>>| {
            x.map(|x| {
                chrono::DateTime::<chrono::Local>::from(x)
                    .format("%Y-%m-%d %H:%M:%S")
                    .to_string()
            })
            .unwrap_or_else(|| "-".to_string())
        };
        let status = match &self.status {
            SyncStatus::Planned => String::new(),
            SyncStatus::Done => match self.action {
                SyncAction::BackUp => " [backed up]".to_string(),
                SyncAction::Restore => " [restored]".to_string(),
                _ => String::new(),
            },
            SyncStatus::Skipped(why) => format!(" [skipped: {why}]"),
            SyncStatus::Failed(why) => format!(" [FAILED: {why}]"),
        };
        format!(
            "{}: {} (this PC: {}, share: {}){}",
            self.game,
            self.action.label(),
            fmt(&self.local_newest),
            fmt(&self.shared_newest),
            status
        )
    }
}

/// Compare and (unless `preview`) synchronize games against the shared folder.
///
/// * `share`: the shared backup folder (normally `config.backup.path`).
/// * `games`: specific games to sync; empty means every game whose saves
///   were found locally or on the share. When empty, games unchecked on the
///   Backup screen are not uploaded and games unchecked on the Restore screen
///   are not downloaded.
pub fn synchronize(
    config: &Config,
    manifest: &Manifest,
    share: &StrictPath,
    games: &[String],
    preview: bool,
    cancel: Option<&AtomicBool>,
) -> Result<Vec<SyncOutcome>, Error> {
    if !preview {
        prepare_backup_target(share)?;
    }

    let layout = BackupLayout::new(share.clone());
    let shared_games = layout.restorable_game_set();
    let games_specified = !games.is_empty();

    let subjects: Vec<String> = if games_specified {
        games.to_vec()
    } else {
        let mut all: std::collections::BTreeSet<String> = manifest.processable_titles().cloned().collect();
        all.extend(shared_games.iter().cloned());
        all.into_iter().collect()
    };

    let roots = config.expanded_roots();
    let title_finder = TitleFinder::new(config, manifest, shared_games.clone());
    let steam = SteamShortcuts::scan(&title_finder);
    let launchers = Launchers::scan(&roots, manifest, &subjects, &title_finder, None);
    let prefix_candidates = semantic::PrefixCandidates::new(config, manifest, &roots, &launchers, &steam, &subjects);
    let filter = &config.backup.filter;

    log::info!("beginning share sync with {} candidates (preview: {preview})", subjects.len());

    let mut outcomes: Vec<SyncOutcome> = subjects
        .par_iter()
        .filter_map(|name| {
            if cancel.is_some_and(|x| x.load(Ordering::Relaxed)) || name.trim().is_empty() {
                return None;
            }

            let wine_ctx = prefix_candidates.for_game(name, config);

            let local = manifest.0.get(name).and_then(|game| {
                let previous = layout.latest_backup(
                    name,
                    ScanKind::Backup,
                    &config.redirects,
                    config.restore.reverse_redirects,
                    &config.restore.toggled_paths,
                    config.backup.only_constructive,
                    wine_ctx.as_ref(),
                );
                if filter.excludes(games_specified, previous.is_some(), &game.cloud) {
                    return None;
                }
                Some(scan_game_for_backup(
                    game,
                    name,
                    &roots,
                    &app_dir(),
                    &launchers,
                    filter,
                    None,
                    &config.backup.toggled_paths,
                    &config.backup.toggled_registry,
                    previous.as_ref(),
                    &config.redirects,
                    config.restore.reverse_redirects,
                    &steam,
                    config.backup.only_constructive,
                ))
            });

            let mut game_layout = layout.game_layout(name);
            let shared = shared_games
                .contains(name)
                .then(|| {
                    game_layout.scan_for_restoration(
                        name,
                        &BackupId::Latest,
                        &config.redirects,
                        config.restore.reverse_redirects,
                        &config.restore.toggled_paths,
                        &config.restore.toggled_registry,
                        wine_ctx.as_ref(),
                    )
                })
                .filter(|x| x.backup.is_some());

            let local = local.filter(has_data);
            let shared = shared.filter(has_data);

            let local_newest = local.as_ref().and_then(newest_local);
            let shared_newest = shared.as_ref().and_then(newest_shared);

            let action = decide(local.as_ref(), shared.as_ref(), local_newest, shared_newest)?;

            let mut outcome = SyncOutcome {
                game: name.clone(),
                action,
                local_newest,
                shared_newest,
                status: SyncStatus::Planned,
                safety_copy: None,
            };

            match action {
                SyncAction::InSync => {
                    outcome.status = SyncStatus::Done;
                }
                SyncAction::Conflict => {
                    outcome.status = SyncStatus::Skipped("can't tell which side is newer".to_string());
                }
                SyncAction::BackUp => {
                    if !games_specified && !config.is_game_enabled_for_backup(name) {
                        outcome.status = SyncStatus::Skipped("unchecked on the Backup screen".to_string());
                    } else if !preview {
                        let local = local.as_ref().expect("backup implies local data");
                        outcome.status = match game_layout.back_up(
                            local,
                            &chrono::Utc::now(),
                            &config.backup.format,
                            config.backup_retention_for_game(name),
                            config.backup.only_constructive,
                        ) {
                            Some(info) if !info.successful() => SyncStatus::Failed(format!(
                                "{} item(s) could not be backed up",
                                info.failed_files.len() + info.failed_registry.len()
                            )),
                            _ => SyncStatus::Done,
                        };
                    }
                }
                SyncAction::Restore => {
                    if !games_specified && !config.is_game_enabled_for_restore(name) {
                        outcome.status = SyncStatus::Skipped("unchecked on the Restore screen".to_string());
                    } else if !preview {
                        let shared = shared.as_ref().expect("restore implies shared data");
                        match preserve_local_files(name, shared) {
                            Err(e) => {
                                outcome.status =
                                    SyncStatus::Failed(format!("could not make safety copy of local saves: {e}"));
                            }
                            Ok(safety_copy) => {
                                outcome.safety_copy = safety_copy;
                                let info = game_layout.restore(shared, &config.restore.toggled_registry);
                                outcome.status = if info.successful() {
                                    SyncStatus::Done
                                } else {
                                    SyncStatus::Failed(format!(
                                        "{} item(s) could not be restored",
                                        info.failed_files.len() + info.failed_registry.len()
                                    ))
                                };
                            }
                        }
                    }
                }
            }

            log::info!("share sync: {}", outcome.describe());
            Some(outcome)
        })
        .collect();

    outcomes.sort_by(|a, b| {
        crate::scan::compare_games_by_name(config.display_name(&a.game), config.display_name(&b.game))
    });

    log::info!("completed share sync");
    Ok(outcomes)
}

fn has_data(scan: &ScanInfo) -> bool {
    scan.can_report_game() && !scan.all_ignored()
}

/// Decide what to do with one game. `None` means there is nothing on either side.
fn decide(
    local: Option<&ScanInfo>,
    shared: Option<&ScanInfo>,
    local_newest: Option<chrono::DateTime<chrono::Utc>>,
    shared_newest: Option<chrono::DateTime<chrono::Utc>>,
) -> Option<SyncAction> {
    match (local, shared) {
        (None, None) => None,
        (Some(_), None) => Some(SyncAction::BackUp),
        (None, Some(_)) => Some(SyncAction::Restore),
        (Some(local), Some(shared)) => {
            // A backup would add nothing new / a restore would change nothing.
            let backup_is_noop = local.overall_change() == ScanChange::Same;
            let restore_is_noop = shared.overall_change() == ScanChange::Same;

            if backup_is_noop && restore_is_noop {
                return Some(SyncAction::InSync);
            }

            let action = match (local_newest, shared_newest) {
                (Some(l), Some(s)) => {
                    let diff = (l - s).num_seconds();
                    if diff > TOLERANCE_SECONDS {
                        SyncAction::BackUp
                    } else if diff < -TOLERANCE_SECONDS {
                        SyncAction::Restore
                    } else {
                        SyncAction::Conflict
                    }
                }
                (Some(_), None) => SyncAction::BackUp,
                (None, Some(_)) => SyncAction::Restore,
                (None, None) => SyncAction::Conflict,
            };

            Some(match action {
                SyncAction::BackUp if backup_is_noop => SyncAction::InSync,
                SyncAction::Restore if restore_is_noop => SyncAction::InSync,
                x => x,
            })
        }
    }
}

/// Newest modification time among this PC's live save files.
fn newest_local(scan: &ScanInfo) -> Option<chrono::DateTime<chrono::Utc>> {
    scan.found_files
        .iter()
        .filter(|(_, file)| !file.ignored && file.change != ScanChange::Removed)
        .filter_map(|(scan_key, _)| scan_key.get_mtime().ok())
        .map(chrono::DateTime::<chrono::Utc>::from)
        .max()
}

/// Newest modification time among the files stored in the latest backup.
/// Ludusavi keeps each save file's original modification time inside the backup,
/// so this reflects when the save was last written on whichever PC made it.
/// Falls back to the time the backup was made.
fn newest_shared(scan: &ScanInfo) -> Option<chrono::DateTime<chrono::Utc>> {
    let mut archives: HashMap<StrictPath, Option<zip::ZipArchive<std::fs::File>>> = HashMap::new();

    let newest = scan
        .found_files
        .iter()
        .filter(|(_, file)| !file.ignored)
        .filter_map(|(scan_key, file)| match &file.container {
            None => scan_key.get_mtime().ok().map(chrono::DateTime::<chrono::Utc>::from),
            Some(container) => {
                let archive = archives
                    .entry(container.clone())
                    .or_insert_with(|| container.open().ok().and_then(|x| zip::ZipArchive::new(x).ok()));
                let entry = archive.as_mut()?.by_name(scan_key.raw()).ok()?;
                zip_time_to_utc(entry.last_modified()?)
            }
        })
        .max();

    newest.or_else(|| scan.backup.as_ref().map(|x| *x.when()))
}

/// Ludusavi writes zip timestamps in UTC (see `StrictPath::get_mtime_zip`).
fn zip_time_to_utc(time: zip::DateTime) -> Option<chrono::DateTime<chrono::Utc>> {
    let date = chrono::NaiveDate::from_ymd_opt(time.year() as i32, time.month() as u32, time.day() as u32)?;
    let clock = chrono::NaiveTime::from_hms_opt(time.hour() as u32, time.minute() as u32, time.second() as u32)?;
    Some(chrono::DateTime::from_naive_utc_and_offset(
        chrono::NaiveDateTime::new(date, clock),
        chrono::Utc,
    ))
}

/// Copy local files that a restore is about to overwrite into a safety folder.
fn preserve_local_files(name: &str, scan: &ScanInfo) -> Result<Option<StrictPath>, String> {
    let targets: Vec<&StrictPath> = scan
        .found_files
        .iter()
        .filter(|(_, file)| !file.ignored && file.change != ScanChange::Same)
        .map(|(scan_key, file)| file.effective(scan_key))
        .filter(|path| path.is_file())
        .collect();

    if targets.is_empty() {
        return Ok(None);
    }

    let folder = app_dir()
        .joined("sync-safety")
        .joined(escape_folder_name(name))
        .joined(chrono::Utc::now().format("%Y%m%dT%H%M%SZ").to_string());
    folder.create_dirs().map_err(|e| e.to_string())?;

    let mut index = String::new();
    for (i, target) in targets.iter().enumerate() {
        let stored = format!("{i}-{}", target.leaf().unwrap_or_else(|| "file".to_string()));
        target
            .copy_to(&folder.joined(&stored))
            .map_err(|e| format!("{}: {e}", target.render()))?;
        index.push_str(&format!("{stored}\t{}\n", target.render()));
    }
    folder
        .joined("index.txt")
        .write_with_content(&index)
        .map_err(|e| e.to_string())?;

    Ok(Some(folder))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::scan::ScannedFile;
    use velcro::hash_map;

    fn scan(change: ScanChange) -> ScanInfo {
        ScanInfo {
            found_files: hash_map! { "a".into(): ScannedFile::with_change(1, "h", change) },
            ..Default::default()
        }
    }

    fn t(secs: i64) -> Option<chrono::DateTime<chrono::Utc>> {
        chrono::DateTime::from_timestamp(1_700_000_000 + secs, 0)
    }

    #[test]
    fn nothing_anywhere() {
        assert_eq!(None, decide(None, None, None, None));
    }

    #[test]
    fn only_one_side() {
        let s = scan(ScanChange::New);
        assert_eq!(Some(SyncAction::BackUp), decide(Some(&s), None, t(0), None));
        assert_eq!(Some(SyncAction::Restore), decide(None, Some(&s), None, t(0)));
    }

    #[test]
    fn identical_is_in_sync() {
        let s = scan(ScanChange::Same);
        assert_eq!(Some(SyncAction::InSync), decide(Some(&s), Some(&s), t(0), t(100)));
    }

    #[test]
    fn newest_wins() {
        let d = scan(ScanChange::Different);
        assert_eq!(Some(SyncAction::BackUp), decide(Some(&d), Some(&d), t(100), t(0)));
        assert_eq!(Some(SyncAction::Restore), decide(Some(&d), Some(&d), t(0), t(100)));
    }

    #[test]
    fn same_time_is_conflict() {
        let d = scan(ScanChange::Different);
        assert_eq!(Some(SyncAction::Conflict), decide(Some(&d), Some(&d), t(0), t(1)));
    }

    #[test]
    fn noop_direction_is_in_sync() {
        let same = scan(ScanChange::Same);
        let diff = scan(ScanChange::Different);
        // Local is newer, but the backup already contains it.
        assert_eq!(Some(SyncAction::InSync), decide(Some(&same), Some(&diff), t(100), t(0)));
        // Share is newer, but restoring would change nothing.
        assert_eq!(Some(SyncAction::InSync), decide(Some(&diff), Some(&same), t(0), t(100)));
    }

    #[test]
    fn zip_time_roundtrip() {
        let zipped = zip::DateTime::from_date_and_time(2024, 6, 15, 12, 34, 56).unwrap();
        assert_eq!(
            chrono::DateTime::parse_from_rfc3339("2024-06-15T12:34:56Z").unwrap(),
            zip_time_to_utc(zipped).unwrap()
        );
    }
}
