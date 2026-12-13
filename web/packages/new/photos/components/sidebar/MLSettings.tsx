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
import { RowButtonGroup, RowSwitch } from "ente-base/components/RowButton";
import { ActivityIndicator } from "ente-base/components/mui/ActivityIndicator";
import { FocusVisibleButton } from "ente-base/components/mui/FocusVisibleButton";
import {
    TitledNestedSidebarDrawer,
    type NestedSidebarDrawerVisibilityProps,
} from "ente-base/components/mui/SidebarDrawer";
import { useBaseContext } from "ente-base/context";
import {
    deleteAllEmbeddings,
    disableML,
    enableML,
    refreshMLStatus,
    reindexEntireLibrary,
    type MLStatus,
} from "ente-new/photos/services/ml";
import { t } from "i18next";
import React, { useEffect, useState } from "react";
import { Trans } from "react-i18next";
import { openURL } from "../../utils/web";
import { useMLStatusSnapshot } from "../utils/use-snapshot";
import { useWrapAsyncOperation } from "../utils/use-wrap-async";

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
        // Close the FaceConsent drawer, come back to ourselves.
        setOpenFaceConsent(false);
    });

    const handleDisableML = useWrapAsyncOperation(disableML);

    useEffect(() => {
        if (!open) return;
        refreshMLStatus();
        const timer = setInterval(refreshMLStatus, 1500);
        return () => clearInterval(timer);
    }, [open]);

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
    /** Called when the user enables ML. */
    onEnable: () => void;
    /**
     *  If true, a footnote describing the magic search feature will be shown.
     */
    showMagicSearchHint?: boolean;
}

export const EnableML: React.FC<EnableMLProps> = ({
    onEnable,
    showMagicSearchHint,
}) => {
    const moreDetails = () =>
        openURL("https://ente.com/help/photos/features/machine-learning");

    return (
        <Stack sx={{ gap: "32px", py: "20px", px: 2 }}>
            <Typography sx={{ color: "text.muted" }}>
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
                <Typography variant="small" sx={{ color: "text.faint" }}>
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
            {...{ open, onClose }}
            onRootClose={handleRootClose}
            title={t("ml_consent_title")}
        >
            <FaceConsent onConsent={onConsent} onCancel={onClose} />
        </TitledNestedSidebarDrawer>
    );
};

interface FaceConsentProps {
    /** Called when the user provides their consent. */
    onConsent: () => void;
    /** Called when the user cancels out. */
    onCancel: () => void;
}

export const FaceConsent: React.FC<FaceConsentProps> = ({
    onConsent,
    onCancel,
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
        <Stack sx={{ gap: "32px", py: "20px", px: "8px" }}>
            <Typography component="div" sx={{ color: "text.muted", px: "8px" }}>
                <Trans
                    i18nKey={"ml_consent_description"}
                    components={{ a: privacyPolicyLink }}
                />
            </Typography>
            <FormGroup sx={{ width: "100%" }}>
                <FormControlLabel
                    sx={{ color: "text.muted", ml: 0, mt: 2 }}
                    control={
                        <Checkbox
                            size="small"
                            checked={acceptTerms}
                            onChange={(e) => setAcceptTerms(e.target.checked)}
                        />
                    }
                    label={t("ml_consent_confirmation")}
                />
            </FormGroup>
            <Stack sx={{ gap: "8px", px: "8px" }}>
                <FocusVisibleButton
                    fullWidth
                    color="accent"
                    disabled={!acceptTerms}
                    onClick={onConsent}
                >
                    {t("ml_consent")}
                </FocusVisibleButton>
                <FocusVisibleButton
                    fullWidth
                    color="secondary"
                    onClick={onCancel}
                >
                    {t("cancel")}
                </FocusVisibleButton>
            </Stack>
        </Stack>
    );
};

interface ManageMLProps {
    /** The {@link MLStatus}; a non-disabled one. */
    mlStatus: Exclude<MLStatus, { phase: "disabled" }>;
    /** Called when the user wants to disable ML. */
    onDisableML: () => void;
}

const ManageML: React.FC<ManageMLProps> = ({ mlStatus, onDisableML }) => {
    const { showMiniDialog } = useBaseContext();

    const { phase, phaseFailed, nSyncedFiles, nTotalFiles } = mlStatus;

    let status: string;
    switch (phase) {
        case "scheduled":
            status = t("indexing_status_scheduled");
            break;
        case "fetching":
            status = t("indexing_status_fetching");
            break;
        case "indexing":
            status = mlStatus.details?.clearing
                ? "Deleting embeddings"
                : t("indexing_status_running");
            break;
        case "clustering":
            status = t("people");
            break;
        default:
            status = mlStatus.details?.pausedAfterClear
                ? "Cleared (paused)"
                : phaseFailed
                  ? t("error")
                  : t("indexing_status_done");
            break;
    }

    // Show processed as percentages along with exact counts and active task info.
    const percent = nTotalFiles
        ? Math.min(100, Math.round((100 * nSyncedFiles) / nTotalFiles))
        : 100;
    const details = mlStatus.details;
    const processed =
        nTotalFiles > 0
            ? `${percent}% (${nSyncedFiles.toLocaleString()} / ${nTotalFiles.toLocaleString()})`
            : `${percent}%`;

    let activitySummary: string;
    switch (details?.currentStage) {
        case "clearing_server": {
            const cleared = details.clearing?.clearedCount ?? 0;
            activitySummary = `Deleting server & local embeddings (${cleared.toLocaleString()} cleared)`;
            break;
        }
        case "downloading":
            activitySummary = "Downloading original photo";
            break;
        case "indexing":
            activitySummary = "Computing FP32 & face embeddings";
            break;
        case "uploading":
            activitySummary = "Syncing encrypted mldata to cloud";
            break;
        case "hydrating": {
            const done = details.hydratingProcessed ?? 0;
            const total = details.hydratingTotal ?? 0;
            activitySummary =
                total > 0
                    ? `Checking cloud vectors (${done.toLocaleString()} / ${total.toLocaleString()})`
                    : "Checking cloud vectors";
            break;
        }
        case "clustering":
            activitySummary = `Clustering faces (${nSyncedFiles.toLocaleString()} / ${nTotalFiles.toLocaleString()})`;
            break;
        default:
            activitySummary = details?.pausedAfterClear
                ? "Server & local embeddings deleted"
                : phase === "done"
                  ? "Idle — library up to date"
                  : phase === "scheduled" && (details?.nPendingFiles ?? 0) > 0
                    ? `${details!.nPendingFiles.toLocaleString()} photos queued`
                    : "Waiting";
            break;
    }

    const activeFileLine = details?.currentItem
        ? details.activeItemsCount && details.activeItemsCount > 1
            ? `${details.currentItem} (+${details.activeItemsCount - 1} more)`
            : details.currentItem
        : undefined;

    const runtime = details?.runtime;
    const formatDevice = (dev: "cuda" | "cpu" | "loading" | "idle") => {
        switch (dev) {
            case "cuda":
                return "NVIDIA CUDA GPU";
            case "cpu":
                return "CPU";
            case "loading":
                return "Initializing...";
            default:
                return "Ready";
        }
    };
    const visionComputeText = runtime
        ? `${formatDevice(runtime.visionDevice)} · ${runtime.softTokens.toLocaleString()} tokens${runtime.lastImageMs !== undefined ? ` (${runtime.lastImageMs} ms)` : ""}`
        : "EmbeddingGemma 2 FP32";
    const textComputeText = runtime
        ? `${formatDevice(runtime.textDevice)}${runtime.lastTextMs !== undefined ? ` (${runtime.lastTextMs} ms)` : ""}`
        : "Ready";

    const isClearing = Boolean(details?.clearing);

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

    const confirmReindexLibrary = () =>
        showMiniDialog({
            title: "Re-index entire library?",
            message:
                "This clears local ML caches and runs a full indexing pass across your library. If server embeddings were deleted, every photo will be recomputed from full-resolution originals and synced to the cloud.",
            continue: {
                text: "Re-index",
                color: "accent",
                action: () => void reindexEntireLibrary(),
            },
        });

    const confirmDeleteAllOnly = () =>
        showMiniDialog({
            title: "Delete server & local embeddings?",
            message:
                "This permanently deletes all CLIP search and face embeddings from both this device and the Ente server (mobile and desktop will lose visual/face search results until re-indexed). Photos and albums themselves are not deleted.",
            continue: {
                text: "Delete all",
                color: "critical",
                action: () =>
                    void deleteAllEmbeddings({ reindexAfter: false }),
            },
        });

    const confirmDeleteAndReindex = () =>
        showMiniDialog({
            title: "Delete all embeddings & re-index?",
            message:
                "This deletes all existing CLIP and face embeddings on both the Ente server and this device, then immediately re-indexes every photo from full-resolution originals at EmbeddingGemma 2 FP32 precision and syncs them back to the cloud.",
            continue: {
                text: "Delete & re-index",
                color: "critical",
                action: () =>
                    void deleteAllEmbeddings({ reindexAfter: true }),
            },
        });

    const infoRow = (label: string, value: string, highlight?: boolean) => (
        <Stack
            direction="row"
            sx={{
                gap: 2,
                px: 2,
                py: 1.25,
                justifyContent: "space-between",
                alignItems: "center",
            }}
        >
            <Typography variant="small" sx={{ color: "text.faint", flexShrink: 0 }}>
                {label}
            </Typography>
            <Typography
                variant="small"
                sx={{
                    textAlign: "right",
                    color: highlight ? "warning.main" : "text.base",
                    overflow: "hidden",
                    textOverflow: "ellipsis",
                    whiteSpace: "nowrap",
                    maxWidth: "65%",
                }}
                title={value}
            >
                {value}
            </Typography>
        </Stack>
    );

    return (
        <Stack sx={{ px: "16px", py: "20px", gap: 3 }}>
            <Stack sx={{ gap: 3 }}>
                <RowButtonGroup>
                    <RowSwitch
                        label={t("enabled")}
                        checked={true}
                        onClick={confirmDisableML}
                    />
                </RowButtonGroup>
            </Stack>

            <Stack>
                <Stack
                    direction="row"
                    sx={{
                        gap: 2,
                        px: 2,
                        pt: 1,
                        pb: 1.5,
                        justifyContent: "space-between",
                    }}
                >
                    <Typography sx={{ color: "text.faint" }}>
                        {t("indexing")}
                    </Typography>
                    <Typography>{status}</Typography>
                </Stack>
                <Box sx={{ px: 2, pb: 1.5 }}>
                    <LinearProgress
                        variant="determinate"
                        value={percent}
                        sx={{ borderRadius: 1, height: 6 }}
                    />
                </Box>
                <Divider sx={{ mx: 1.5 }} />
                <Stack
                    direction="row"
                    sx={{
                        gap: 2,
                        px: 2,
                        pt: 1.5,
                        pb: 1.25,
                        justifyContent: "space-between",
                    }}
                >
                    <Typography sx={{ color: "text.faint" }}>
                        {t("processed")}
                    </Typography>
                    <Typography sx={{ textAlign: "right" }}>
                        {processed}
                    </Typography>
                </Stack>
                <Divider sx={{ mx: 1.5 }} />
                {infoRow("Activity", activitySummary)}
                {activeFileLine && (
                    <>
                        <Divider sx={{ mx: 1.5 }} />
                        {infoRow("Current photo", activeFileLine)}
                    </>
                )}
            </Stack>

            {details && (
                <Stack>
                    <Typography
                        variant="small"
                        sx={{ color: "text.faint", px: 2, pb: 0.75 }}
                    >
                        Library Index
                    </Typography>
                    {infoRow(
                        "Searchable photos",
                        details.nClipIndexed.toLocaleString(),
                    )}
                    <Divider sx={{ mx: 1.5 }} />
                    {infoRow(
                        "Face-indexed files",
                        details.nFaceIndexed.toLocaleString(),
                    )}
                    {(details.nPendingFiles > 0 || phase !== "done") && (
                        <>
                            <Divider sx={{ mx: 1.5 }} />
                            {infoRow(
                                "Remaining queue",
                                details.nPendingFiles.toLocaleString(),
                            )}
                        </>
                    )}
                    {details.nFailedFiles > 0 && (
                        <>
                            <Divider sx={{ mx: 1.5 }} />
                            {infoRow(
                                "Failed / skipped",
                                details.nFailedFiles.toLocaleString(),
                                phaseFailed,
                            )}
                        </>
                    )}
                </Stack>
            )}

            <Stack>
                <Typography
                    variant="small"
                    sx={{ color: "text.faint", px: 2, pb: 0.75 }}
                >
                    Engine & Sync
                </Typography>
                {infoRow(
                    "Model",
                    runtime
                        ? `${runtime.model} · 768d`
                        : "EmbeddingGemma 2 (FP32 · 768d)",
                )}
                <Divider sx={{ mx: 1.5 }} />
                {infoRow("Image encoder", visionComputeText)}
                <Divider sx={{ mx: 1.5 }} />
                {infoRow("Query encoder", textComputeText)}
                <Divider sx={{ mx: 1.5 }} />
                {infoRow("Input source", "Full-resolution originals")}
                <Divider sx={{ mx: 1.5 }} />
                {infoRow("Cloud sync", "Encrypted (Desktop & Mobile)")}
            </Stack>

            <Stack sx={{ gap: 1 }}>
                <Typography
                    variant="small"
                    sx={{ color: "text.faint", px: 2 }}
                >
                    Index Management
                </Typography>
                <Button
                    fullWidth
                    color="secondary"
                    disabled={isClearing}
                    onClick={confirmReindexLibrary}
                >
                    Re-index entire library
                </Button>
                <Button
                    fullWidth
                    color="critical"
                    disabled={isClearing}
                    onClick={confirmDeleteAndReindex}
                >
                    Delete all & re-index library
                </Button>
                <Button
                    fullWidth
                    color="critical"
                    variant="outlined"
                    disabled={isClearing}
                    onClick={confirmDeleteAllOnly}
                >
                    Delete server & local embeddings
                </Button>
            </Stack>
        </Stack>
    );
};
