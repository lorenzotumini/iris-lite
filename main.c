/*
 * Iris Lite CLI Application
 *
 * Command-line interface for image generation.
 *
 * Usage:
 *   iris -d model/ -p "prompt" -o output.png [options]
 *
 * Options:
 *   -d, --dir PATH        Path to model directory (safetensors)
 *   -p, --prompt TEXT     Text prompt for generation
 *   -o, --output PATH     Output image path
 *   -W, --width N         Output width (default: 256)
 *   -H, --height N        Output height (default: 256)
 *   -s, --steps N         Number of sampling steps (default: 4)
 *   -S, --seed N          Random seed (-1 for random)
 *   -i, --input PATH      Input image for img2img
 *   -q, --quiet           No output, just generate
 *   -v, --verbose         Extra detailed output
 *   -h, --help            Show help
 */

#if defined(__linux__) && defined(USE_OPENBLAS) && !defined(_GNU_SOURCE)
#define _GNU_SOURCE
#endif
#include "iris.h"
#include "iris_kernels.h"
#include "iris_cli.h"
#include "terminals.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <getopt.h>
#include <limits.h>
#include <time.h>
#include <sys/time.h>
#include <unistd.h>
#ifdef IRIS_CPU_AUTO_THREADS
#include <sched.h>
#endif

#ifdef USE_METAL
#include "iris_metal.h"
#endif

#ifdef IRIS_DEV
#include "iris_dev.h"
#endif
#ifdef IRIS_CUDA_UNIFIED
#include "iris_cuda_offload.h"
#endif

#ifdef USE_BLAS
#ifdef __APPLE__
#include <sys/sysctl.h>
#else
/* OpenBLAS introspection functions */
extern int openblas_get_num_threads(void);
extern int openblas_get_num_procs(void);
extern char *openblas_get_corename(void);
extern char *openblas_get_config(void);
extern void openblas_set_num_threads(int num_threads);
#endif
#endif

/* ========================================================================
 * Verbosity Levels
 * ======================================================================== */

typedef enum {
    OUTPUT_QUIET = 0,    /* No output */
    OUTPUT_NORMAL = 1,   /* Progress and essential info */
    OUTPUT_VERBOSE = 2   /* Detailed debugging info */
} output_level_t;

static output_level_t output_level = OUTPUT_NORMAL;

/* ========================================================================
 * CLI Progress Callbacks
 * ======================================================================== */

static int cli_current_step = 0;
static int cli_legend_printed = 0;

/* Called at the start of each sampling step */
static void cli_step_callback(int step, int total) {
    if (output_level == OUTPUT_QUIET) return;

    /* Print legend before first step */
    if (!cli_legend_printed) {
        fprintf(stderr, "Denoising (d=double block, s=single blocks, F=final):\n");
        cli_legend_printed = 1;
    }

    /* Print newline to end previous step's progress (if any) */
    if (cli_current_step > 0) {
        fprintf(stderr, "\n");
    }
    cli_current_step = step;
    fprintf(stderr, "  Step %d/%d ", step, total);
    fflush(stderr);
}

/* Called for each substep within transformer forward */
static void cli_substep_callback(iris_substep_type_t type, int index, int total) {
    if (output_level == OUTPUT_QUIET) return;
    (void)total;

    switch (type) {
        case IRIS_SUBSTEP_DOUBLE_BLOCK:
            fputc('d', stderr);
            break;
        case IRIS_SUBSTEP_SINGLE_BLOCK:
            /* Print 's' every 5 single blocks to avoid too much output */
            if ((index + 1) % 5 == 0) {
                fputc('s', stderr);
            }
            break;
        case IRIS_SUBSTEP_FINAL_LAYER:
            fputc('F', stderr);
            break;
    }
    fflush(stderr);
}

/* Track phase timing (wall-clock) */
static struct timeval cli_phase_start_tv;
static const char *cli_current_phase = NULL;

/* Called at phase boundaries (encoding text, decoding image, etc.) */
static void cli_phase_callback(const char *phase, int done) {
    if (output_level == OUTPUT_QUIET) return;

    if (!done) {
        /* If we were showing step progress, end that line first */
        if (cli_current_step > 0) {
            fprintf(stderr, "\n");
            cli_current_step = 0;
        }

        /* Phase starting */
        cli_current_phase = phase;
        gettimeofday(&cli_phase_start_tv, NULL);

        /* Capitalize first letter for display */
        char display[64];
        strncpy(display, phase, sizeof(display) - 1);
        display[sizeof(display) - 1] = '\0';
        if (display[0] >= 'a' && display[0] <= 'z') {
            display[0] -= 32;
        }

        fprintf(stderr, "%s...", display);
        fflush(stderr);
    } else {
        /* Phase finished */
        struct timeval now;
        gettimeofday(&now, NULL);
        double elapsed = (now.tv_sec - cli_phase_start_tv.tv_sec) +
                         (now.tv_usec - cli_phase_start_tv.tv_usec) / 1000000.0;
        fprintf(stderr, " done (%.1fs)\n", elapsed);
        cli_current_phase = NULL;
    }
}

/* Set up CLI progress callbacks */
static void cli_setup_progress(void) {
    cli_current_step = 0;
    cli_legend_printed = 0;
    cli_current_phase = NULL;
    iris_step_callback = cli_step_callback;
    iris_substep_callback = cli_substep_callback;
    iris_phase_callback = cli_phase_callback;
}

/* Clean up after generation (print final newline) */
static void cli_finish_progress(void) {
    if (cli_current_step > 0) {
        fprintf(stderr, "\n");
        cli_current_step = 0;
    }
    iris_step_callback = NULL;
    iris_substep_callback = NULL;
    iris_phase_callback = NULL;
}

/* ========================================================================
 * Timing Helper (wall-clock time)
 * ======================================================================== */

static struct timeval timer_start_tv;

static void timer_begin(void) {
    gettimeofday(&timer_start_tv, NULL);
}

static double timer_end(void) {
    struct timeval now;
    gettimeofday(&now, NULL);
    return (now.tv_sec - timer_start_tv.tv_sec) +
           (now.tv_usec - timer_start_tv.tv_usec) / 1000000.0;
}

/* ========================================================================
 * Output Helpers
 * ======================================================================== */

/* Print if not quiet */
#define LOG_NORMAL(...) do { if (output_level >= OUTPUT_NORMAL) fprintf(stderr, __VA_ARGS__); } while(0)

/* Print only in verbose mode */
#define LOG_VERBOSE(...) do { if (output_level >= OUTPUT_VERBOSE) fprintf(stderr, __VA_ARGS__); } while(0)

#ifdef IRIS_CPU_AUTO_THREADS
/* Count distinct physical cores within our affinity mask. Use the first
 * sibling as a core ID even when that sibling itself is outside the mask. */
static void configure_cpu_threads(void) {
    if (getenv("OPENBLAS_NUM_THREADS") || getenv("OPENBLAS_DEFAULT_NUM_THREADS") ||
        getenv("GOTO_NUM_THREADS") || getenv("OMP_NUM_THREADS")) return;

    /* A CUDA binary can also run entirely on CPU, by request or fallback. */
    iris_backend_info backend;
    iris_get_backend_info(&backend);
    if (backend.gpu_available) return;

    cpu_set_t allowed, cores;
    if (sched_getaffinity(0, sizeof(allowed), &allowed) != 0) return;
    CPU_ZERO(&cores);
    for (int i = 0; i < CPU_SETSIZE; i++) {
        if (!CPU_ISSET(i, &allowed)) continue;
        char path[128];
        snprintf(path, sizeof(path),
                 "/sys/devices/system/cpu/cpu%d/topology/thread_siblings_list", i);
        FILE *f = fopen(path, "r");
        if (!f) return;
        unsigned first;
        int ok = fscanf(f, "%u", &first);
        fclose(f);
        if (ok != 1 || first >= CPU_SETSIZE) return;
        CPU_SET(first, &cores);
    }

    int logical = CPU_COUNT(&allowed);
    int physical = CPU_COUNT(&cores);
    int limit = openblas_get_num_threads();
    if (logical > limit) logical = limit;
    if (physical > logical) physical = logical;
    if (physical < 1) return;

    openblas_set_num_threads(physical);
    iris_cpu_auto_workers = logical < IRIS_CPU_INT8_MAX_THREADS ? logical : IRIS_CPU_INT8_MAX_THREADS;
    LOG_NORMAL("Auto threads: %d BLAS, up to %d INT8 workers, 1 BLAS thread per attention worker\n",
               openblas_get_num_threads(), iris_cpu_auto_workers);
}
#endif

/* ========================================================================
 * Usage and Help
 * ======================================================================== */

/* Default values */
#define DEFAULT_WIDTH 256
#define DEFAULT_HEIGHT 256
#define DEFAULT_STEPS 4
#define MAX_INPUT_IMAGES 16

static void print_usage(const char *prog) {
    fprintf(stderr, "Iris Lite - C Image Generation\n\n");
    fprintf(stderr, "Usage: %s [options]\n", prog);
    fprintf(stderr, "       %s --upscale fast|quality -i INPUT -o OUTPUT (no model directory)\n\n", prog);
    fprintf(stderr, "Required:\n");
    fprintf(stderr, "  -d, --dir PATH        Path to model directory\n");
    fprintf(stderr, "  -p, --prompt TEXT     Text prompt for generation\n");
    fprintf(stderr, "  -o, --output PATH     Output image path (.png, .ppm)\n\n");
    fprintf(stderr, "Generation options:\n");
    fprintf(stderr, "  -W, --width N         Output width (default: %d, Fast: %d)\n", DEFAULT_WIDTH, IRIS_RDM_SIZE);
    fprintf(stderr, "  -H, --height N        Output height (default: %d, Fast: %d)\n", DEFAULT_HEIGHT, IRIS_RDM_SIZE);
    fprintf(stderr, "  -s, --steps N         Sampling steps (auto, 1 Fast / 4 Klein / 50 base / 9 zimage /\n");
    fprintf(stderr, "                        16 flux3 distilled / 50 flux3 base)\n");
    fprintf(stderr, "  -g, --guidance N      CFG guidance scale (default: auto, 1.0 distilled / 4.0 base / 0.0 zimage /\n");
    fprintf(stderr, "                        0.0 flux3 distilled / 3.5 flux3 base)\n");
    fprintf(stderr, "  -S, --seed N          Random seed (-1 for random)\n");
    fprintf(stderr, "      --linear          Use linear timestep schedule\n");
    fprintf(stderr, "      --power           Use power curve timestep schedule (default alpha: 2.0)\n");
    fprintf(stderr, "      --power-alpha N   Set power schedule exponent (default: 2.0)\n");
    fprintf(stderr, "      --sigmoid         Use Flux shifted sigmoid schedule\n");
    fprintf(stderr, "      --flowmatch       Use Z-Image FlowMatch Euler schedule\n");
    fprintf(stderr, "      --progressive MODE  balanced (2+1+1) or refined (2+2), distilled Klein 4B, 4 steps\n");
    fprintf(stderr, "                          preview pauses after step 2 to choose a finish, keep or discard\n");
    fprintf(stderr, "      --composition     Match four-step framing (Quality --steps 3, experimental)\n");
    fprintf(stderr, "      --detail          Favor fine texture (Quality --steps 3, experimental)\n\n");
    fprintf(stderr, "Model options:\n");
    fprintf(stderr, "      --base            Force base model mode (undistilled, CFG enabled)\n\n");
    fprintf(stderr, "Reference images (img2img / multi-reference):\n");
    fprintf(stderr, "  -i, --input PATH      Reference image (can specify up to %d)\n", MAX_INPUT_IMAGES);
    fprintf(stderr, "                        Multiple -i flags combine images via in-context conditioning\n\n");
    fprintf(stderr, "Output options:\n");
    fprintf(stderr, "  -q, --quiet           Silent mode, no output\n");
    fprintf(stderr, "  -v, --verbose         Detailed output\n");
    fprintf(stderr, "      --show            Display image in terminal (auto-detects Kitty/Ghostty/iTerm2/WezTerm/Konsole)\n");
    fprintf(stderr, "      --upscale MODE    2x final image: fast (Lanczos), quality (x2plus with Lanczos color)\n");
    fprintf(stderr, "      --upscale-previews Enlarge displayed and saved previews 2x with Lanczos\n");
    fprintf(stderr, "      --show-steps      Display each denoising step (slower)\n");
    fprintf(stderr, "      --show-predictions Display FLUX.2 clean predictions before the final step\n");
    fprintf(stderr, "      --save-steps      Save intermediate latents as NAME-step-N.png\n");
    fprintf(stderr, "      --save-predictions Save FLUX.2 predictions as NAME-prediction-N.png\n");
    fprintf(stderr, "      --zoom N          Terminal image zoom factor (default: 2 for Retina)\n\n");
    fprintf(stderr, "Other options:\n");
    fprintf(stderr, "  -e, --embeddings PATH Load pre-computed text embeddings\n");
    fprintf(stderr, "      --save-embeddings PATH Encode a prompt to a new FP32 file and exit\n");
    fprintf(stderr, "      --text-context MODE FLUX.2 prompt length: auto (default), adaptive (distilled 4B), 512\n");
#ifdef IRIS_CUDA_UNIFIED
    fprintf(stderr, "      --cuda-mode MODE  auto (default), device, stream, hybrid or cpu\n");
#endif
    fprintf(stderr, "  -m, --mmap            Use memory-mapped weights (default, fastest on MPS)\n");
    fprintf(stderr, "      --no-mmap         Disable mmap, load all weights upfront\n");
    fprintf(stderr, "      --no-license-info Suppress non-commercial license warning\n");
    fprintf(stderr, "      --blas-threads N  Override automatic CPU threading (OpenBLAS only)\n");
    fprintf(stderr, "      --encoder MODE    FLUX.2 reference encoder: auto (default), taef2, original\n");
    fprintf(stderr, "      --decoder MODE    FLUX.2 output decoder: auto (default), taef2, original\n");
    fprintf(stderr, "                        original also selects the original encoder unless overridden\n");
    fprintf(stderr, "  -h, --help            Show this help\n\n");
    fprintf(stderr, "Examples:\n");
    fprintf(stderr, "  %s -d iris-lite-fast -p \"a cat on a rainbow\" -o draft.png\n", prog);
    fprintf(stderr, "  %s -d iris-lite-quality -p \"oil painting\" -i photo.png -o art.png\n", prog);
    fprintf(stderr, "  %s -d iris-lite-quality -p \"combine them\" -i car.png -i beach.png -o result.png\n", prog);
}

/* ========================================================================
 * Main
 * ======================================================================== */

static void cleanup_backends(void) {
    static int cleaned = 0;
    if (cleaned) return;
    cleaned = 1;
#ifdef USE_METAL
    iris_metal_cleanup();
#endif
#ifdef IRIS_DEV
    iris_dev_cleanup();
#endif
}

int main(int argc, char *argv[]) {
#ifdef USE_METAL
    iris_metal_init();
#endif

    /* Command line options */
    static struct option long_options[] = {
        {"dir",        required_argument, 0, 'd'},
        {"prompt",     required_argument, 0, 'p'},
        {"output",     required_argument, 0, 'o'},
        {"width",      required_argument, 0, 'W'},
        {"height",     required_argument, 0, 'H'},
        {"steps",      required_argument, 0, 's'},
        {"guidance",   required_argument, 0, 'g'},
        {"seed",       required_argument, 0, 'S'},
        {"input",      required_argument, 0, 'i'},
        {"embeddings", required_argument, 0, 'e'},
        {"save-embeddings", required_argument, 0, 262},
        {"noise",      required_argument, 0, 'n'},
        {"quiet",      no_argument,       0, 'q'},
        {"verbose",    no_argument,       0, 'v'},
        {"help",       no_argument,       0, 'h'},
        {"version",    no_argument,       0, 'V'},
        {"mmap",       no_argument,       0, 'm'},
        {"no-mmap",    no_argument,       0, 'M'},
        {"show",       no_argument,       0, 'k'},
        {"show-steps", no_argument,       0, 'K'},
        {"show-predictions", no_argument, 0, 266},
        {"save-steps", no_argument,       0, 267},
        {"upscale", required_argument, 0, 271},
        {"upscale-previews", no_argument, 0, 272},
        {"save-predictions", no_argument, 0, 268},
        {"zoom",       required_argument, 0, 'z'},
        {"base",       no_argument,       0, 'B'},
        {"linear",     no_argument,       0, 'L'},
        {"power",      no_argument,       0, 256},
        {"power-alpha",required_argument, 0, 257},
        {"sigmoid",    no_argument,       0, 260},
        {"flowmatch",  no_argument,       0, 261},
        {"progressive", required_argument, 0, 273},
        {"composition",no_argument,       0, 269},
        {"detail",     no_argument,       0, 270},
        {"debug-py",   no_argument,       0, 'D'},
        {"no-license-info", no_argument, 0, 258},
        {"blas-threads",required_argument, 0, 259},
        {"decoder",    required_argument, 0, 263},
        {"encoder",    required_argument, 0, 265},
        {"text-context", required_argument, 0, 264},
#ifdef IRIS_CUDA_UNIFIED
        {"cuda-mode", required_argument, 0, 274},
#endif
        {0, 0, 0, 0}
    };

    /* Parse arguments */
    char *model_dir = NULL;
    iris_decoder decoder = IRIS_DECODER_AUTO;
    iris_encoder encoder = IRIS_ENCODER_AUTO;
    int encoder_set = 0;
    int text_context = 0;
    char *prompt = NULL;
    char *output_path = NULL;
    char *input_paths[MAX_INPUT_IMAGES] = {NULL};
    int num_inputs = 0;
    char *embeddings_path = NULL;
    char *save_embeddings_path = NULL;
    char *noise_path = NULL;

    iris_params params = {
        .width = DEFAULT_WIDTH,
        .height = DEFAULT_HEIGHT,
        .num_steps = 0,   /* 0 = auto from model type */
        .seed = -1,
        .guidance = 0.0f, /* 0 = auto from model type */
        .power_alpha = 2.0f
    };

    int width_set = 0, height_set = 0, steps_set = 0;
    int preset = IRIS_SCHEDULE_DEFAULT;
    int use_mmap = 1;  /* mmap is default (fastest on MPS) */
    int show_image = 0;
    int previews = 0;
    iris_upscale_mode upscale = IRIS_UPSCALE_NONE;
    int generation_args = 0;
    int debug_py = 0;
    int force_base = 0;
    int no_license_info = 0;
    int blas_threads = 0; (void)blas_threads;
#ifdef IRIS_CUDA_UNIFIED
    const char *cuda_mode_arg = NULL;
#endif
    term_graphics_proto graphics_proto = detect_terminal_graphics();

    int opt;
    while ((opt = getopt_long(argc, argv, "d:p:o:W:H:s:g:S:i:t:e:n:qvhVmMD",
                              long_options, NULL)) != -1) {
        if (opt != 271 && opt != 274 && opt != 'i' && opt != 'o' && opt != 'k' && opt != 'q' &&
            opt != 'v' && opt != 259 && opt != 'z') generation_args = 1;
        switch (opt) {
            case 'd': model_dir = optarg; break;
            case 'p': prompt = optarg; break;
            case 'o': output_path = optarg; break;
            case 'W': params.width = atoi(optarg); width_set = 1; break;
            case 'H': params.height = atoi(optarg); height_set = 1; break;
            case 's': params.num_steps = atoi(optarg); steps_set = 1; break;
            case 'g': params.guidance = atof(optarg); break;
            case 'S': params.seed = atoll(optarg); break;
            case 'i':
                if (num_inputs < MAX_INPUT_IMAGES) {
                    input_paths[num_inputs++] = optarg;
                } else {
                    fprintf(stderr, "Warning: Maximum %d input images supported\n", MAX_INPUT_IMAGES);
                }
                break;
            case 'e': embeddings_path = optarg; break;
            case 262: save_embeddings_path = optarg; break;
            case 'n': noise_path = optarg; break;
            case 'q': output_level = OUTPUT_QUIET; break;
            case 'v': output_level = OUTPUT_VERBOSE; iris_verbose = 1; break;
#ifdef IRIS_CUDA_UNIFIED
            case 274:
                cuda_mode_arg = optarg;
                break;
#endif
            case 'h': print_usage(argv[0]); return 0;
            case 'V':
                fprintf(stderr, "Iris Lite v1.0.0\n");
                return 0;
            case 'm': use_mmap = 1; break;
            case 'M': use_mmap = 0; break;
            case 'k': show_image = 1; break;
            case 'K': previews |= IRIS_SHOW_STEPS; break;
            case 266: previews |= IRIS_SHOW_PREDICTIONS; break;
            case 267: previews |= IRIS_SAVE_STEPS; break;
            case 268: previews |= IRIS_SAVE_PREDICTIONS; break;
            case 271:
                upscale = iris_cli_upscale_mode(optarg);
                if (!upscale) return 1;
                break;
            case 272: previews |= IRIS_UPSCALE_PREVIEWS; break;
            case 'z': terminal_set_zoom(atoi(optarg)); break;
            case 'B': force_base = 1; break;
            case 'L': params.schedule = IRIS_SCHEDULE_LINEAR; break;
            case 256: params.schedule = IRIS_SCHEDULE_POWER; break;
            case 257: params.power_alpha = atof(optarg); params.schedule = IRIS_SCHEDULE_POWER; break;
            case 260: params.schedule = IRIS_SCHEDULE_SIGMOID; break;
            case 261: params.schedule = IRIS_SCHEDULE_FLOWMATCH; break;
            case 273:
            case 269:
            case 270: {
                int choice = opt == 273 ? iris_cli_progressive(optarg) :
                             opt == 269 ? IRIS_SCHEDULE_COMPOSITION : IRIS_SCHEDULE_DETAIL;
                if (choice < 0) return 1;
                if (preset && preset != choice) {
                    fprintf(stderr, "Error: Choose either one progressive mode, --composition or --detail.\n");
                    return 1;
                }
                preset = choice;
                break;
            }
            case 258: no_license_info = 1; break;
            case 'D': debug_py = 1; break;
            case 259: blas_threads = atoi(optarg); break;
            case 265:
                if (!strcmp(optarg, "auto")) encoder = IRIS_ENCODER_AUTO;
                else if (!strcmp(optarg, "original")) encoder = IRIS_ENCODER_ORIGINAL;
                else if (!strcmp(optarg, "taef2")) encoder = IRIS_ENCODER_TAEF2;
                else {
                    fprintf(stderr, "Invalid --encoder '%s' (choose auto, taef2 or original)\n", optarg);
                    return 1;
                }
                encoder_set = 1;
                break;
            case 264:
                if (!strcmp(optarg, "auto")) text_context = 0;
                else if (!strcmp(optarg, "adaptive")) text_context = IRIS_TEXT_CONTEXT_ADAPTIVE;
                else if (!strcmp(optarg, "512")) text_context = IRIS_MAX_SEQ_LEN;
                else {
                    fprintf(stderr, "Invalid --text-context '%s' (choose auto, adaptive or 512)\n", optarg);
                    return 1;
                }
                break;
            case 263:
                if (!strcmp(optarg, "auto")) decoder = IRIS_DECODER_AUTO;
                else if (!strcmp(optarg, "original")) decoder = IRIS_DECODER_ORIGINAL;
                else if (!strcmp(optarg, "taef2")) decoder = IRIS_DECODER_TAEF2;
                else {
                    fprintf(stderr, "Invalid --decoder '%s' (choose auto, taef2 or original)\n", optarg);
                    return 1;
                }
                break;
            default:
                print_usage(argv[0]);
                return 1;
        }
    }

    /* BLAS: apply thread setting regardless of quiet mode */
#if defined(USE_BLAS) && !defined(USE_METAL) && !defined(__APPLE__)
    if (blas_threads > 0) openblas_set_num_threads(blas_threads);
#endif

#ifdef IRIS_CUDA_UNIFIED
    if (cuda_mode_arg) {
        if (iris_set_cuda_mode(cuda_mode_arg) != 0) {
            fprintf(stderr, "Error: invalid --cuda-mode '%s' (choose auto, device, stream, hybrid or cpu)\n",
                    cuda_mode_arg);
            return 1;
        }
    } else if (iris_cuda_mode() == IRIS_CUDA_INVALID) {
        fprintf(stderr, "Error: invalid IRIS_CUDA_MODE '%s' (choose auto, device, stream, hybrid or cpu)\n",
                getenv("IRIS_CUDA_MODE"));
        return 1;
    }
#endif

    if (!model_dir && upscale) {
        if (num_inputs != 1 || !output_path || generation_args || optind != argc) {
            fprintf(stderr, "Usage: %s --upscale fast|quality -i INPUT -o OUTPUT\n", argv[0]);
            return 1;
        }
        if (iris_cli_upscale_file(input_paths[0], output_path, upscale)) return 1;
        LOG_NORMAL("Saved 2x upscale to %s\n", output_path);
        if (show_image) terminal_display_png(output_path, graphics_proto);
        return 0;
    }

    /* Validate required arguments */
    if (!model_dir) {
        fprintf(stderr, "Error: Model directory (-d) is required\n\n");
        print_usage(argv[0]);
        return 1;
    }

    if (text_context && embeddings_path) {
        fprintf(stderr, "Error: -e uses the saved context. Select --text-context when encoding with --save-embeddings.\n");
        return 1;
    }
    if (save_embeddings_path &&
        (!prompt || embeddings_path || output_path || num_inputs || noise_path ||
         debug_py || show_image || previews || upscale)) {
        fprintf(stderr, "Error: --save-embeddings requires -p and runs in encode-only mode\n");
        return 1;
    }

    int interactive_mode = (!prompt && !embeddings_path && !output_path && !debug_py);

    if (interactive_mode && upscale) {
        fprintf(stderr, "Error: use !upscale fast or !upscale quality on the selected interactive image.\n");
        return 1;
    }
    if (upscale && !iris_upscale_available(upscale)) {
        fprintf(stderr, "Error: install x2plus with ./download_model.sh x2plus or check IRIS_X2PLUS_PATH.\n");
        return 1;
    }
    if (!interactive_mode && previews == IRIS_UPSCALE_PREVIEWS) {
        fprintf(stderr, "Error: --upscale-previews requires a show or save preview option.\n");
        return 1;
    }
    if (!interactive_mode) {
        if (!prompt && !embeddings_path && !debug_py) {
            fprintf(stderr, "Error: Prompt (-p) or embeddings file (-e) is required\n\n");
            print_usage(argv[0]);
            return 1;
        }
        if (!output_path && !save_embeddings_path) {
            fprintf(stderr, "Error: Output path (-o) is required\n\n");
            print_usage(argv[0]);
            return 1;
        }
    }

    /* Validate parameters */
    if (preset) {
        if (params.schedule != IRIS_SCHEDULE_DEFAULT) {
            fprintf(stderr, "Error: A preset cannot be combined with another schedule.\n");
            return 1;
        }
        if ((preset == IRIS_SCHEDULE_PROGRESSIVE_BALANCED ||
             preset == IRIS_SCHEDULE_PROGRESSIVE_REFINED ||
             preset == IRIS_SCHEDULE_PROGRESSIVE_PREVIEW) && (noise_path || debug_py || save_embeddings_path)) {
            fprintf(stderr, "Error: --progressive requires generation without external noise or --debug-py.\n");
            return 1;
        }
        params.schedule = preset;
    }
    if (params.width < 64 || params.width > 4096) {
        fprintf(stderr, "Error: Width must be between 64 and 4096\n");
        return 1;
    }
    if (params.height < 64 || params.height > 4096) {
        fprintf(stderr, "Error: Height must be between 64 and 4096\n");
        return 1;
    }
    if (steps_set && (params.num_steps < 1 || params.num_steps > IRIS_MAX_STEPS)) {
        fprintf(stderr, "Error: Steps must be between 1 and %d\n", IRIS_MAX_STEPS);
        return 1;
    }

#ifdef IRIS_DEV
    iris_dev_init();
#endif
    atexit(cleanup_backends);
    /* Backend banner (suppressed by --quiet) */
    if (output_level != OUTPUT_QUIET) {
#ifdef IRIS_CUDA_UNIFIED
        iris_backend_info info;
        iris_get_backend_info(&info);
        fprintf(stderr, "CUDA: %s, requested %s, using %s\n", info.device,
                info.cuda_mode, strcmp(info.execution, "cpu") == 0 ? "CPU" : info.execution);
#elif defined(IRIS_DEV)
        if (iris_dev_available())
            fprintf(stderr, "GPU: %s\n", iris_dev_name());
        else
            fprintf(stderr, "GPU: none found, running on the CPU\n");
#endif
#ifdef USE_METAL
        if (iris_metal_available()) {
            long ncpu = sysconf(_SC_NPROCESSORS_ONLN);
            char cpu_brand[128] = "Apple Silicon";
            size_t len = sizeof(cpu_brand);
            sysctlbyname("machdep.cpu.brand_string", cpu_brand, &len, NULL, 0);
            fprintf(stderr, "MPS: Metal GPU | %s | %ld cores\n", cpu_brand, ncpu);
        }
#elif defined(USE_BLAS)
#ifdef __APPLE__
        {
            char cpu_brand[128] = "Apple Silicon";
            size_t len = sizeof(cpu_brand);
            sysctlbyname("machdep.cpu.brand_string", cpu_brand, &len, NULL, 0);
            long ncpu = sysconf(_SC_NPROCESSORS_ONLN);
            fprintf(stderr, "BLAS: Accelerate | %s | %ld cores\n", cpu_brand, ncpu);
            if (blas_threads > 0)
                fprintf(stderr, "Warning: --blas-threads ignored (Accelerate manages threading automatically)\n");
        }
#else
        fprintf(stderr, "BLAS: OpenBLAS | %s | %d threads / %d procs\n",
                openblas_get_corename(),
                openblas_get_num_threads(),
                openblas_get_num_procs());
        fprintf(stderr, "      %s\n", openblas_get_config());
#endif
#else
        fprintf(stderr, "CPU: generic C kernels\n");
#endif
    }

    /* Set seed */
    int64_t actual_seed;
    if (params.seed >= 0) {
        actual_seed = params.seed;
    } else {
        actual_seed = (int64_t)time(NULL);
    }
    iris_set_seed(actual_seed);
    LOG_NORMAL("Seed: %lld\n", (long long)actual_seed);

    /* Verbose header */
    LOG_VERBOSE("Iris Lite Image Generator\n");
    LOG_VERBOSE("================================\n");
    LOG_VERBOSE("Model: %s\n", model_dir);
    if (prompt) LOG_VERBOSE("Prompt: %s\n", prompt);
    LOG_VERBOSE("Output: %s\n", save_embeddings_path ? save_embeddings_path : output_path);
    if (num_inputs > 0) {
        LOG_VERBOSE("Input images: %d\n", num_inputs);
        for (int i = 0; i < num_inputs; i++) {
            LOG_VERBOSE("  [%d] %s\n", i + 1, input_paths[i]);
        }
    }
    LOG_VERBOSE("\n");

    /* Load model (VAE only at startup, other components loaded on-demand) */
    LOG_NORMAL("Loading VAE...");
    if (output_level >= OUTPUT_NORMAL) fflush(stderr);
    timer_begin();

    iris_ctx *ctx = encoder_set ? iris_load_dir_with_vae(model_dir, encoder, decoder)
                                : iris_load_dir_with_decoder(model_dir, decoder);
    if (!ctx) {
        fprintf(stderr, "\nError: Failed to load model: %s\n", iris_get_error());
        return 1;
    }

    /* Enable mmap mode if requested (reduces memory, slower inference) */
    iris_set_mmap(ctx, use_mmap);
    if (use_mmap) {
        LOG_VERBOSE("  Using mmap mode for text encoder (lower memory)\n");
    }

    /* Override model type if --base was specified */
    if (force_base) {
        if (iris_is_rdm(ctx)) {
            fprintf(stderr, "\nError: Fast is a one-step distilled model and cannot use --base.\n");
            iris_free(ctx);
            return 1;
        }
        iris_set_base_mode(ctx);
    }

    if (iris_set_text_context(ctx, text_context) != 0) {
        fprintf(stderr, "\nError: --text-context %s\n", iris_get_error());
        iris_free(ctx);
        return 1;
    }

    /* Resolve auto-parameters now that we know the model type */
    if (iris_is_rdm(ctx)) {
        if (!width_set) params.width = IRIS_RDM_SIZE;
        if (!height_set) params.height = IRIS_RDM_SIZE;
    }
    if (!steps_set || params.num_steps <= 0)
        params.num_steps = iris_default_steps(ctx);
    if (params.guidance <= 0)
        params.guidance = iris_default_guidance(ctx);

    iris_set_progressive_callback(ctx, iris_cli_choose_progressive, ctx);
    if (iris_validate_schedule(ctx, &params) != 0) {
        fprintf(stderr, "\nError: %s\n", iris_get_error());
        iris_free(ctx);
        return 1;
    }

    double load_time = timer_end();
    LOG_NORMAL(" done (%.1fs)\n", load_time);
#ifdef IRIS_CPU_AUTO_THREADS
    if (blas_threads <= 0 && !iris_is_zimage(ctx) && !iris_is_flux3(ctx))
        configure_cpu_threads();
#endif
    LOG_NORMAL("Model: %s\n", iris_model_info(ctx));
    if (num_inputs) LOG_NORMAL("Image encoder: %s\n", iris_encoder_name(ctx));
    LOG_NORMAL("Decoder: %s\n", iris_decoder_name(ctx));
    LOG_VERBOSE("Size: %dx%d\n", params.width, params.height);
    LOG_VERBOSE("Steps: %d\n", params.num_steps);
    if (preset) LOG_VERBOSE("Schedule: %s\n", iris_cli_schedule_name(ctx, preset));
    if (iris_is_rdm(ctx) && params.num_steps != 1)
        fprintf(stderr, "Warning: Fast was trained for one step. Omit --steps for the recommended schedule.\n");

    /* License notice for models with usage restrictions (9B, FLUX.3) */
    const char *license = iris_license_notice(ctx);
    if (license && !no_license_info && output_level != OUTPUT_QUIET) {
        fprintf(stderr, "\nNOTE: %s\n"
                        "(use --no-license-info to suppress this message)\n\n", license);
    }

    if (iris_cli_check_previews(ctx, &previews) != 0) {
        iris_free(ctx);
        return 1;
    }

    /* Interactive mode: start REPL */
    if (interactive_mode) {
        int rc = iris_cli_run(ctx, model_dir, previews, &params);
        iris_free(ctx);
        return rc;
    }

    /* The noninteractive CLI encodes a distilled prompt just once. */
    iris_set_text_encoder_cache(ctx, 0);

    /* Set up progress callbacks (for normal and verbose modes) */
    if (output_level >= OUTPUT_NORMAL) {
        cli_setup_progress();
    }

    if (save_embeddings_path) {
        int rc = iris_save_text_embeddings(ctx, prompt, save_embeddings_path);
        if (rc != 0)
            fprintf(stderr, "Error: %s\n", iris_get_error());
        else
            LOG_NORMAL("Saved FP32 embeddings to %s\n", save_embeddings_path);
        iris_free(ctx);
        return rc != 0;
    }

    iris_cli_start_previews(ctx, previews, output_path, actual_seed, params.num_steps,
                            output_level == OUTPUT_QUIET);

    /* Generate image */
    iris_image *output = NULL;
    struct timeval total_start_tv;
    gettimeofday(&total_start_tv, NULL);

    if (debug_py) {
        /* ============== Debug mode: use Python inputs ============== */
        LOG_NORMAL("Debug mode: loading Python inputs from /tmp/py_*.bin\n");
        output = iris_img2img_debug_py(ctx, &params);
    } else if (num_inputs > 0) {
        /* ============== Image-to-image mode (single or multi-reference) ============== */
        LOG_NORMAL("Loading %d input image%s...", num_inputs, num_inputs > 1 ? "s" : "");
        if (output_level >= OUTPUT_NORMAL) fflush(stderr);
        timer_begin();

        iris_image *inputs[MAX_INPUT_IMAGES];
        for (int i = 0; i < num_inputs; i++) {
            inputs[i] = iris_image_load(input_paths[i]);
            if (!inputs[i]) {
                fprintf(stderr, "\nError: Failed to load input image: %s\n", input_paths[i]);
                for (int j = 0; j < i; j++) iris_image_free(inputs[j]);
                iris_free(ctx);
                return 1;
            }
        }

        LOG_NORMAL(" done (%.1fs)\n", timer_end());
        for (int i = 0; i < num_inputs; i++) {
            LOG_VERBOSE("  Input[%d]: %dx%d, %d channels\n",
                        i + 1, inputs[i]->width, inputs[i]->height, inputs[i]->channels);
        }

        /* Without an explicit size the library uses the first reference's */
        if (!width_set || !height_set) params.width = params.height = 0;

        /* Generate with multi-reference */
        output = iris_multiref(ctx, prompt, (const iris_image **)inputs, num_inputs, &params);

        for (int i = 0; i < num_inputs; i++) {
            iris_image_free(inputs[i]);
        }

    } else if (embeddings_path) {
        /* ============== External embeddings mode ============== */
        LOG_NORMAL("Loading embeddings...");
        if (output_level >= OUTPUT_NORMAL) fflush(stderr);
        timer_begin();

        FILE *emb_file = fopen(embeddings_path, "rb");
        if (!emb_file) {
            fprintf(stderr, "\nError: Failed to open embeddings file: %s\n", embeddings_path);
            iris_free(ctx);
            return 1;
        }

        int text_dim = iris_text_dim(ctx);
        size_t row_bytes = text_dim > 0 ? (size_t)text_dim * sizeof(float) : 0;
        long file_size = fseek(emb_file, 0, SEEK_END) == 0 ? ftell(emb_file) : -1;
        if (file_size <= 0 || !row_bytes || (size_t)file_size % row_bytes ||
            (size_t)file_size / row_bytes > INT_MAX || fseek(emb_file, 0, SEEK_SET) != 0) {
            fprintf(stderr, "\nError: Invalid FP32 embeddings file: %s\n", embeddings_path);
            fclose(emb_file);
            iris_free(ctx);
            return 1;
        }
        int text_seq = (int)((size_t)file_size / row_bytes);
        int expected_rows = iris_text_rows(ctx);
        if (iris_is_rdm(ctx) && text_seq != expected_rows) {
            fprintf(stderr, "\nError: Expected %d embedding rows, got %d. Re-encode with this model.\n",
                    expected_rows, text_seq);
            fclose(emb_file);
            iris_free(ctx);
            return 1;
        }
        if (!iris_is_rdm(ctx) && !iris_is_zimage(ctx) && !iris_is_flux3(ctx) && text_seq == IRIS_RDM_SEQ_LEN)
            fprintf(stderr, "\nWarning: This looks like a Fast embedding. Re-encode with this model.\n");

        float *text_emb = malloc((size_t)file_size);
        if (!text_emb || fread(text_emb, 1, (size_t)file_size, emb_file) != (size_t)file_size) {
            fprintf(stderr, "\nError: Failed to read embeddings file\n");
            free(text_emb);
            fclose(emb_file);
            iris_free(ctx);
            return 1;
        }
        fclose(emb_file);

        LOG_NORMAL(" done (%.1fs)\n", timer_end());
        LOG_VERBOSE("  Embeddings: %d tokens x %d dims (%.2f MB)\n",
                    text_seq, text_dim, file_size / (1024.0 * 1024.0));

        /* Load noise if provided */
        float *noise = NULL;
        int noise_size = 0;
        if (noise_path) {
            LOG_VERBOSE("Loading noise from %s...\n", noise_path);

            FILE *noise_file = fopen(noise_path, "rb");
            if (!noise_file) {
                fprintf(stderr, "Error: Failed to open noise file: %s\n", noise_path);
                free(text_emb);
                iris_free(ctx);
                return 1;
            }

            fseek(noise_file, 0, SEEK_END);
            long noise_file_size = ftell(noise_file);
            fseek(noise_file, 0, SEEK_SET);

            noise_size = noise_file_size / sizeof(float);
            noise = (float *)malloc(noise_file_size);
            if (fread(noise, 1, noise_file_size, noise_file) != (size_t)noise_file_size) {
                fprintf(stderr, "Error: Failed to read noise file\n");
                free(noise);
                free(text_emb);
                fclose(noise_file);
                iris_free(ctx);
                return 1;
            }
            fclose(noise_file);
            LOG_VERBOSE("  Noise: %d floats\n", noise_size);
        }

        /* Generate */
        if (noise) {
            output = iris_generate_with_embeddings_and_noise(ctx, text_emb, text_seq,
                                                              noise, noise_size, &params);
            free(noise);
        } else {
            output = iris_generate_with_embeddings(ctx, text_emb, text_seq, &params);
        }
        free(text_emb);

    } else {
        /* ============== Text-to-image mode ============== */
        /* Note: iris_generate handles text encoding internally.
         * We can't easily time it separately without modifying the library.
         * The progress callbacks will show denoising progress. */
        output = iris_generate(ctx, prompt, &params);
    }

    /* Finish progress display */
    cli_finish_progress();

    int preview_error = iris_cli_end_previews(&output);
    if (preview_error < 0) {
        iris_free(ctx);
        return 0;
    }

    if (!output) {
        fprintf(stderr, "Error: Generation failed: %s\n", iris_get_error());
        iris_free(ctx);
        return 1;
    }

    struct timeval total_end_tv;
    gettimeofday(&total_end_tv, NULL);
    double total_time = (total_end_tv.tv_sec - total_start_tv.tv_sec) +
                        (total_end_tv.tv_usec - total_start_tv.tv_usec) / 1000000.0;
    LOG_VERBOSE("Generated in %.1fs total\n", total_time);
    LOG_VERBOSE("  Output: %dx%d, %d channels\n",
                output->width, output->height, output->channels);

    if (upscale) {
        iris_free(ctx);
        ctx = NULL;
        LOG_NORMAL("Upscaling to %dx%d...\n", output->width*2, output->height*2);
        iris_image *large = iris_upscale(output, upscale);
        if (!large) {
            fprintf(stderr, "Error: upscaling failed. Saving the native image instead.\n");
            preview_error = 1;
        } else {
            iris_image_free(output);
            output = large;
        }
    }

    /* Save output */
    LOG_NORMAL("Saving...");
    if (output_level >= OUTPUT_NORMAL) fflush(stderr);
    timer_begin();

    if (iris_image_save_with_seed(output, output_path, actual_seed) != 0) {
        fprintf(stderr, "\nError: Failed to save image: %s\n", output_path);
        iris_image_free(output);
        iris_free(ctx);
        return 1;
    }

    LOG_NORMAL(" %s %dx%d (%.1fs)\n", output_path, output->width, output->height, timer_end());

    /* Display image in terminal if requested */
    if (show_image) {
        terminal_display_png(output_path, graphics_proto);
    }

    /* Print total time (always, unless quiet) */
    struct timeval final_tv;
    gettimeofday(&final_tv, NULL);
    double total_time_final = (final_tv.tv_sec - total_start_tv.tv_sec) +
                              (final_tv.tv_usec - total_start_tv.tv_usec) / 1000000.0;
    LOG_NORMAL("Total generation time: %.1f seconds\n", load_time + total_time_final);

    /* Cleanup */
    iris_image_free(output);
    iris_free(ctx);
    cleanup_backends();

    return preview_error ? 1 : 0;
}
