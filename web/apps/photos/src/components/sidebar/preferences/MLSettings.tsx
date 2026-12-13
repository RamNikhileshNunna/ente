import { useWrapAsyncOperation } from "@/components/utils/use-wrap-async";
import {
    Box,
    Button,
    Checkbox,
    Divider,
    FormControlLabel,
    FormGroup,
    LinearProgress,
    Link,
    Stack,
    Typography,
} from "@mui/material";
import { EnteSwitch } from "ente-base/components/EnteSwitch";
import { ActivityIndicator } from "ente-base/components/mui/ActivityIndicator";
import { FocusVisibleButton } from "ente-base/components/mui/FocusVisibleButton";
import {
    TitledNestedSidebarDrawer,
    type NestedSidebarDrawerVisibilityProps,
} from "ente-base/components/mui/SidebarDrawer";
import {
    v2CancelButtonSx,
    v2SubmitButtonSx,
} from "ente-base/components/SingleInput.styles";
import { RowCard } from "ente-base/components/v2/RowCard";
import { useBaseContext } from "ente-base/context";
import { useMLStatusSnapshot } from "ente-new/photos/components/utils/use-snapshot";
import {
    deleteAllEmbeddings,
    disableML,
    enableML,
    refreshMLStatus,
    reindexEntireLibrary,
    type MLStatus,
} from "ente-new/photos/services/ml";
import { openURL } from "ente-new/photos/utils/web";
import { t } from "i18next";
import React, { useEffect, useState } from "react";
import { Trans } from "react-i18next";

export const MLSettings: React.FC<NestedSidebarDrawerVisibilityProps> = ({
    open,
    onClose,
    onRootClose,
}) => {
    const mlStatus = useMLStatusSnapshot();
    const [openFaceConsent, setOpenFaceConsent] = useState(false);

    const handleRootClose = () => {
        onClose();
        onRootClose();
    };

    const handleEnableML = () => setOpenFaceConsent(true);

    const handleConsent = useWrapAsyncOperation(async () => {
        await enableML();
        setOpenFaceConsent(false);
    });

    const handleDisableML = useWrapAsyncOperation(disableML);

    let component: React.ReactNode;
    if (!mlStatus) {
        component = <Loading />;
    } else if (mlStatus.phase == "disabled") {
        component = <EnableML onEnable={handleEnableML} showMagicSearchHint />;
    } else {
        component = (
            <ManageML {...{ mlStatus }} onDisableML={handleDisableML} />
        );
    }

    return (
        <>
            <TitledNestedSidebarDrawer
                maxWidth="440px"
                {...{ open, onClose }}
                onRootClose={handleRootClose}
                title={t("ml_search")}
            >
                {component}
            </TitledNestedSidebarDrawer>

            <FaceConsentDrawer
                open={openFaceConsent}
                onClose={() => setOpenFaceConsent(false)}
                onRootClose={handleRootClose}
                onConsent={handleConsent}
            />
        </>
    );
};

const Loading: React.FC = () => {
    return (
        <Box sx={{ textAlign: "center", pt: 4 }}>
            <ActivityIndicator />
        </Box>
    );
};

interface EnableMLProps {
    onEnable: () => void;
    showMagicSearchHint?: boolean;
}

const EnableML: React.FC<EnableMLProps> = ({
    onEnable,
    showMagicSearchHint,
}) => {
    const moreDetails = () =>
        openURL("https://ente.com/help/photos/features/machine-learning");

    return (
        <Stack sx={{ gap: 3, py: 1, px: 2 }}>
            <Typography sx={{ color: "text.muted", px: 1 }}>
                {t("ml_search_description")}
            </Typography>
            <Stack sx={{ gap: "8px" }}>
                <Button fullWidth color="accent" onClick={onEnable}>
                    {t("enable")}
                </Button>
                <Button fullWidth color="secondary" onClick={moreDetails}>
                    {t("more_details")}
                </Button>
            </Stack>
            {showMagicSearchHint && (
                <Typography variant="small" sx={{ color: "text.faint", px: 1 }}>
                    {t("ml_search_footnote")}
                </Typography>
            )}
        </Stack>
    );
};

type FaceConsentDrawerProps = NestedSidebarDrawerVisibilityProps &
    Pick<FaceConsentProps, "onConsent">;

const FaceConsentDrawer: React.FC<FaceConsentDrawerProps> = ({
    open,
    onClose,
    onRootClose,
    onConsent,
}) => {
    const handleRootClose = () => {
        onClose();
        onRootClose();
    };

    return (
        <TitledNestedSidebarDrawer
            maxWidth="440px"
            {...{ open, onClose }}
            onRootClose={handleRootClose}
            title={t("ml_consent_title")}
        >
            <Box sx={{ px: 3 }}>
                <FaceConsent onConsent={onConsent} onCancel={onClose} />
            </Box>
        </TitledNestedSidebarDrawer>
    );
};

interface FaceConsentProps {
    onConsent: () => void;
    onCancel: () => void;
    submitting?: boolean;
}

export const FaceConsent: React.FC<FaceConsentProps> = ({
    onConsent,
    onCancel,
    submitting = false,
}) => {
    const [acceptTerms, setAcceptTerms] = useState(false);

    useEffect(() => {
        setAcceptTerms(false);
    }, []);

    const privacyPolicyLink = (
        <Link
            target="_blank"
            href="https://ente.com/privacy#8-biometric-information-privacy-policy"
            underline="always"
            sx={{ color: "inherit", textDecorationColor: "inherit" }}
        />
    );

    return (
        <Stack sx={{ gap: "20px" }}>
            <Typography
                component="div"
                sx={{
                    color: "text.muted",
                    fontSize: 14,
                    lineHeight: "20px",
                    "& p:first-of-type": { mt: 0 },
                    "& p:last-of-type": { mb: 0 },
                }}
            >
                <Trans
                    i18nKey={"ml_consent_description"}
                    components={{ a: privacyPolicyLink }}
                />
            </Typography>
            <FormGroup sx={{ width: "100%" }}>
                <FormControlLabel
                    sx={{ color: "text.muted", ml: 0 }}
                    slotProps={{
                        typography: {
                            sx: { fontSize: 14, lineHeight: "20px" },
                        },
                    }}
                    control={
                        <Checkbox
                            size="small"
                            sx={{ pl: 0 }}
                            checked={acceptTerms}
                            disabled={submitting}
                            onChange={(e) => setAcceptTerms(e.target.checked)}
                        />
                    }
                    label={t("ml_consent_confirmation")}
                />
            </FormGroup>
            <Stack sx={{ gap: 1 }}>
                <FocusVisibleButton
                    fullWidth
                    color="accent"
                    disabled={!acceptTerms}
                    loading={submitting}
                    onClick={onConsent}
                    sx={[v2SubmitButtonSx, { flex: "none" }]}
                >
                    {t("ml_consent")}
                </FocusVisibleButton>
                <FocusVisibleButton
                    fullWidth
                    color="secondary"
                    disabled={submitting}
                    onClick={onCancel}
                    sx={[v2CancelButtonSx, { flex: "none" }]}
                >
                    {t("cancel")}
                </FocusVisibleButton>
            </Stack>
        </Stack>
    );
};

interface ManageMLProps {
    mlStatus: Exclude<MLStatus, { phase: "disabled" }>;
    onDisableML: () => void;
}

const DetailRow: React.FC<{
    label: string;
    value: React.ReactNode;
    valueColor?: string;
}> = ({ label, value, valueColor }) => (
    <Box
        sx={{
            display: "flex",
            justifyContent: "space-between",
            alignItems: "baseline",
            gap: 2,
        }}
    >
        <Typography variant="small" sx={{ color: "text.muted", flexShrink: 0 }}>
            {label}
        </Typography>
        <Typography
            variant="small"
            sx={{
                color: valueColor ?? "text.base",
                textAlign: "right",
                wordBreak: "break-word",
                fontWeight: 500,
            }}
        >
            {value}
        </Typography>
    </Box>
);

const ManageML: React.FC<ManageMLProps> = ({ mlStatus, onDisableML }) => {
    const { showMiniDialog } = useBaseContext();
    const [busyAction, setBusyAction] = useState<
        "reindex" | "clear" | "clear-reindex" | null
    >(null);

    const { phase, phaseFailed, nSyncedFiles, nTotalFiles, details } = mlStatus;

    useEffect(() => {
        refreshMLStatus();
        const timer = setInterval(() => refreshMLStatus(), 1000);
        return () => clearInterval(timer);
    }, []);

    let status: string;
    switch (phase) {
        case "scheduled":
            status = t("indexing_status_scheduled");
            break;
        case "fetching":
            status = t("indexing_status_fetching");
            break;
        case "indexing":
            status = details?.clearing
                ? "Clearing server & local embeddings"
                : t("indexing_status_running");
            break;
        case "clustering":
            status = t("people");
            break;
        default:
            status = details?.pausedAfterClear
                ? "Cleared (paused)"
                : phaseFailed
                  ? t("error")
                  : t("indexing_status_done");
            break;
    }

    const percent = nTotalFiles
        ? Math.min(100, Math.round((100 * nSyncedFiles) / nTotalFiles))
        : 100;
    const processed = details?.clearing
        ? `${percent}% (${details.clearing.processed.toLocaleString()} / ${details.clearing.total.toLocaleString()})`
        : `${percent}% (${nSyncedFiles.toLocaleString()} / ${nTotalFiles.toLocaleString()})`;

    const isClearing = Boolean(details?.clearing) || busyAction !== null;

    const activityLabel = (() => {
        if (details?.clearing) {
            return `Cleared ${details.clearing.clearedCount.toLocaleString()} server files (${details.clearing.processed.toLocaleString()} / ${details.clearing.total.toLocaleString()})`;
        }
        switch (details?.currentStage) {
            case "hydrating":
                return details.hydratingTotal
                    ? `Syncing server vectors (${(details.hydratingProcessed ?? 0).toLocaleString()} / ${details.hydratingTotal.toLocaleString()})`
                    : "Checking server vectors";
            case "downloading":
                return "Downloading original photo";
            case "indexing":
                return "Indexing original image (Gemma 2 + faces)";
            case "uploading":
                return "Uploading encrypted vector to cloud";
            case "clustering":
                return "Clustering detected faces";
            default:
                return details?.pausedAfterClear
                    ? "Paused after clear"
                    : "Idle (up to date)";
        }
    })();

    const runtime = details?.runtime;
    const modelSummary = runtime?.model ?? "EmbeddingGemma 2 (FP32)";
    const imageEngineSummary = runtime
        ? runtime.visionDevice === "idle"
            ? `Idle (unloaded · 0 VRAM${
                  runtime.lastImageMs !== undefined
                      ? ` · last ${runtime.lastImageMs} ms`
                      : ""
              })`
            : `${runtime.visionDevice.toUpperCase()} · ${runtime.softTokens} tokens${
                  runtime.lastImageMs !== undefined
                      ? ` · ${runtime.lastImageMs} ms`
                      : ""
              }`
        : "Idle (unloaded · GPU on indexing)";
    const textEngineSummary = runtime
        ? runtime.textDevice === "idle"
            ? `CPU only (unloaded${
                  runtime.lastTextMs !== undefined
                      ? ` · last ${runtime.lastTextMs} ms`
                      : ""
              })`
            : `CPU only${
                  runtime.lastTextMs !== undefined
                      ? ` · ${runtime.lastTextMs} ms`
                      : ""
              }`
        : "CPU only (loads on search)";

    const confirmDisableML = () =>
        showMiniDialog({
            title: t("ml_search_disable"),
            message: t("ml_search_disable_confirm"),
            continue: {
                text: t("disable"),
                color: "critical",
                action: onDisableML,
            },
        });

    const runAction = async (
        action: "reindex" | "clear" | "clear-reindex",
        fn: () => Promise<void>,
    ) => {
        setBusyAction(action);
        try {
            await fn();
        } finally {
            setBusyAction(null);
        }
    };

    const confirmReindex = () =>
        showMiniDialog({
            title: "Re-index entire library",
            message:
                "This clears local cached vectors and re-syncs your library from server mldata or full-resolution originals for any missing images.",
            continue: {
                text: "Re-index library",
                color: "accent",
                action: () => runAction("reindex", () => reindexEntireLibrary()),
            },
        });

    const confirmDeleteAllAndReindex = () =>
        showMiniDialog({
            title: "Delete server & local embeddings and re-index",
            message:
                "This removes all semantic search and face embeddings from both your Ente server account (mldata) and this device, then immediately re-indexes every photo using full-resolution originals in FP32.",
            continue: {
                text: "Delete & re-index",
                color: "critical",
                action: () =>
                    runAction("clear-reindex", () =>
                        deleteAllEmbeddings({ reindexAfter: true }),
                    ),
            },
        });

    const confirmDeleteAllOnly = () =>
        showMiniDialog({
            title: "Delete server & local embeddings",
            message:
                "This removes all semantic search and face embeddings from both your Ente server account (mldata) and this device. Auto-indexing will pause until you click Re-index entire library.",
            continue: {
                text: "Delete embeddings",
                color: "critical",
                action: () =>
                    runAction("clear", () =>
                        deleteAllEmbeddings({ reindexAfter: false }),
                    ),
            },
        });

    return (
        <Stack sx={{ px: 2, py: 1, gap: 1.5, pb: 3 }}>
            <RowCard
                title={t("enabled")}
                endIcon={
                    <EnteSwitch
                        checked
                        disabled={isClearing}
                        onChange={confirmDisableML}
                        slotProps={{ input: { "aria-label": t("enabled") } }}
                    />
                }
            />
            <RowCard
                title={
                    <Typography
                        component="span"
                        sx={{ color: "text.faint", pl: 1 }}
                    >
                        {t("indexing")}
                    </Typography>
                }
                endIcon={
                    <Typography sx={{ textAlign: "right" }}>
                        {status}
                    </Typography>
                }
            />
            <RowCard
                title={
                    <Typography
                        component="span"
                        sx={{ color: "text.faint", pl: 1 }}
                    >
                        {t("processed")}
                    </Typography>
                }
                endIcon={
                    <Typography sx={{ textAlign: "right" }}>
                        {processed}
                    </Typography>
                }
            />
            <Box sx={{ px: 1 }}>
                <LinearProgress
                    variant="determinate"
                    value={percent}
                    sx={{ borderRadius: 1 }}
                />
            </Box>

            <Box
                sx={{
                    p: 2,
                    borderRadius: 2,
                    bgcolor: "fill.faint",
                    display: "flex",
                    flexDirection: "column",
                    gap: 1,
                }}
            >
                <Typography variant="small" sx={{ fontWeight: 600 }}>
                    Live Activity
                </Typography>
                <DetailRow label="Activity" value={activityLabel} />
                {details?.currentItem && (
                    <DetailRow
                        label="Current photo"
                        value={
                            details.activeItemsCount &&
                            details.activeItemsCount > 1
                                ? `${details.currentItem} (+${details.activeItemsCount - 1} more)`
                                : details.currentItem
                        }
                    />
                )}
            </Box>

            {details && (
                <>
                    <Box
                        sx={{
                            p: 2,
                            borderRadius: 2,
                            bgcolor: "fill.faint",
                            display: "flex",
                            flexDirection: "column",
                            gap: 1,
                        }}
                    >
                        <Typography variant="small" sx={{ fontWeight: 600 }}>
                            Library Index
                        </Typography>
                        <DetailRow
                            label="Searchable photos"
                            value={details.nClipIndexed.toLocaleString()}
                        />
                        <DetailRow
                            label="Face-indexed files"
                            value={details.nFaceIndexed.toLocaleString()}
                        />
                        <DetailRow
                            label="Remaining queue"
                            value={details.nPendingFiles.toLocaleString()}
                        />
                        {details.nFailedFiles > 0 && (
                            <DetailRow
                                label="Failed / skipped"
                                value={details.nFailedFiles.toLocaleString()}
                                valueColor="warning.main"
                            />
                        )}
                    </Box>

                    <Box
                        sx={{
                            p: 2,
                            borderRadius: 2,
                            bgcolor: "fill.faint",
                            display: "flex",
                            flexDirection: "column",
                            gap: 1,
                        }}
                    >
                        <Typography variant="small" sx={{ fontWeight: 600 }}>
                            Engine & Sync
                        </Typography>
                        <DetailRow
                            label="Model"
                            value={modelSummary}
                        />
                        <DetailRow
                            label="Image encoder"
                            value={imageEngineSummary}
                        />
                        <DetailRow
                            label="Query encoder"
                            value={textEngineSummary}
                        />
                        <DetailRow
                            label="Input source"
                            value="Full-resolution originals (images & live photos)"
                        />
                        <DetailRow
                            label="Cloud sync"
                            value="Enabled (encrypted mldata)"
                        />
                    </Box>
                </>
            )}

            <Box
                sx={{
                    p: 2,
                    borderRadius: 2,
                    bgcolor: "fill.faint",
                    display: "flex",
                    flexDirection: "column",
                    gap: 1,
                }}
            >
                <Typography variant="small" sx={{ fontWeight: 600 }}>
                    Index Management
                </Typography>
                {details?.pausedAfterClear && (
                    <Typography variant="small" sx={{ color: "text.muted" }}>
                        Indexing is paused after clearing embeddings. Start a
                        re-index below when ready.
                    </Typography>
                )}
                <Divider sx={{ my: 0.5 }} />
                <Button
                    size="small"
                    variant="outlined"
                    color="secondary"
                    disabled={isClearing}
                    onClick={confirmReindex}
                >
                    Re-index entire library
                </Button>
                <Button
                    size="small"
                    variant="outlined"
                    color="critical"
                    disabled={isClearing}
                    onClick={confirmDeleteAllAndReindex}
                >
                    Delete all &amp; re-index library
                </Button>
                <Button
                    size="small"
                    variant="outlined"
                    color="critical"
                    disabled={isClearing}
                    onClick={confirmDeleteAllOnly}
                >
                    Delete server &amp; local embeddings
                </Button>
            </Box>
        </Stack>
    );
};
