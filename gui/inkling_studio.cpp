// inkling_studio.cpp — Native Linux C++17 / GTK3 Studio GUI for sfnx-inkling2-pascal
// Pure Pascal sm_61 (GP104 & GP102) · Inkling-2-Mini + DSpark · Default port 8098
// Zero Electron, zero Node.js, zero libgtk-3-dev headers required (links libgtk-3.so.0).
// Compiles strictly for Intel Ivy Bridge (Xeon E5 v2) & newer (0 AVX2/FMA/BMI2/AVX-512).
//
// Usage:
//   inkling-studio [--host 127.0.0.1] [--port 8098] [--model auto|<id>] [--title "..."]
//                  [--ctl <script>] [--bus-file <path>] [--api-key <key>] [--no-pin]
//   inkling-studio --self-test
//   inkling-studio --self-test-live [--host 127.0.0.1] [--port 8098]

#include <algorithm>
#include <arpa/inet.h>
#include <atomic>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <dirent.h>
#include <errno.h>
#include <fcntl.h>
#include <fstream>
#include <functional>
#include <iomanip>
#include <mutex>
#include <netdb.h>
#include <netinet/in.h>
#include <poll.h>
#include <signal.h>
#include <sstream>
#include <string>
#include <sys/file.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/types.h>
#include <sys/wait.h>
#include <thread>
#include <unistd.h>
#include <vector>

#include "mini_json.hpp"

// -----------------------------------------------------------------------------
// Minimal GTK3 / GDK3 / GLib / GObject C ABI Declarations
// (Zero libgtk-3-dev headers required; links directly to system libgtk-3.so.0)
// -----------------------------------------------------------------------------
extern "C" {
typedef int gboolean;
typedef unsigned int guint;
typedef unsigned int guint32;
typedef unsigned short guint16;
typedef unsigned char guint8;
typedef unsigned long gulong;
typedef void* gpointer;
typedef char gchar;
typedef int gint;
typedef long gssize;

typedef struct _GtkWidget GtkWidget;
typedef struct _GtkWindow GtkWindow;
typedef struct _GtkContainer GtkContainer;
typedef struct _GtkBox GtkBox;
typedef struct _GtkGrid GtkGrid;
typedef struct _GtkPaned GtkPaned;
typedef struct _GtkNotebook GtkNotebook;
typedef struct _GtkTextView GtkTextView;
typedef struct _GtkTextBuffer GtkTextBuffer;
typedef struct _GtkTextMark GtkTextMark;
typedef struct _GtkComboBoxText GtkComboBoxText;
typedef struct _GtkComboBox GtkComboBox;
typedef struct _GtkToggleButton GtkToggleButton;
typedef struct _GtkButton GtkButton;
typedef struct _GtkEntry GtkEntry;
typedef struct _GtkSpinButton GtkSpinButton;
typedef struct _GtkLabel GtkLabel;
typedef struct _GtkProgressBar GtkProgressBar;
typedef struct _GtkScrolledWindow GtkScrolledWindow;
typedef struct _GtkDialog GtkDialog;
typedef struct _GtkFileChooser GtkFileChooser;
typedef struct _GtkCssProvider GtkCssProvider;
typedef struct _GtkStyleProvider GtkStyleProvider;
typedef struct _GdkScreen GdkScreen;
typedef struct _GtkClipboard GtkClipboard;
typedef struct _GError GError;

struct GtkTextIter {
    gpointer dummy[16];
};

struct GdkEventKey {
    int type;
    void* window;
    signed char send_event;
    guint32 time;
    guint state;
    guint keyval;
    gint length;
    gchar* string;
    guint16 hardware_keycode;
    guint8 group;
    guint is_modifier : 1;
};

enum {
    GTK_WINDOW_TOPLEVEL = 0,
    GTK_ORIENTATION_HORIZONTAL = 0,
    GTK_ORIENTATION_VERTICAL = 1,
    GTK_WRAP_WORD_CHAR = 3,
    GTK_POLICY_AUTOMATIC = 1,
    GTK_POLICY_NEVER = 2,
    GTK_STYLE_PROVIDER_PRIORITY_APPLICATION = 600,
    GTK_STYLE_PROVIDER_PRIORITY_USER = 800,
    GTK_FILE_CHOOSER_ACTION_OPEN = 0,
    GTK_RESPONSE_ACCEPT = -3,
    GTK_RESPONSE_CANCEL = -6,
    GDK_SHIFT_MASK = 1 << 0,
    GDK_KEY_Return = 0xff0d,
    GDK_KEY_KP_Enter = 0xff8d
};

void gtk_init(int* argc, char*** argv);
void gtk_main(void);
void gtk_main_quit(void);

GtkWidget* gtk_window_new(int type);
void gtk_window_set_title(GtkWindow* window, const char* title);
void gtk_window_set_default_size(GtkWindow* window, int width, int height);
void gtk_window_get_size(GtkWindow* window, int* width, int* height);
void gtk_window_resize(GtkWindow* window, int width, int height);
void gtk_window_present(GtkWindow* window);
void gtk_window_set_keep_above(GtkWindow* window, gboolean setting);
void gtk_window_stick(GtkWindow* window);
void gtk_window_unstick(GtkWindow* window);
void gtk_window_set_role(GtkWindow* window, const char* role);

GtkWidget* gtk_box_new(int orientation, int spacing);
void gtk_box_pack_start(GtkBox* box, GtkWidget* child, gboolean expand, gboolean fill, guint padding);
void gtk_box_pack_end(GtkBox* box, GtkWidget* child, gboolean expand, gboolean fill, guint padding);

GtkWidget* gtk_grid_new(void);
void gtk_grid_attach(GtkGrid* grid, GtkWidget* child, int left, int top, int width, int height);
void gtk_grid_set_row_spacing(GtkGrid* grid, guint spacing);
void gtk_grid_set_column_spacing(GtkGrid* grid, guint spacing);

GtkWidget* gtk_frame_new(const char* label);

GtkWidget* gtk_paned_new(int orientation);
void gtk_paned_pack1(GtkPaned* paned, GtkWidget* child, gboolean resize, gboolean shrink);
void gtk_paned_pack2(GtkPaned* paned, GtkWidget* child, gboolean resize, gboolean shrink);
void gtk_paned_set_position(GtkPaned* paned, int position);

void gtk_container_add(GtkContainer* container, GtkWidget* widget);
void gtk_container_set_border_width(GtkContainer* container, guint border_width);

GtkWidget* gtk_notebook_new(void);
int gtk_notebook_append_page(GtkNotebook* notebook, GtkWidget* child, GtkWidget* tab_label);
void gtk_notebook_set_current_page(GtkNotebook* notebook, int page_num);

GtkWidget* gtk_label_new(const char* str);
void gtk_label_set_text(GtkLabel* label, const char* str);
void gtk_label_set_xalign(GtkLabel* label, float xalign);

GtkWidget* gtk_progress_bar_new(void);
void gtk_progress_bar_set_fraction(GtkProgressBar* pbar, double fraction);
void gtk_progress_bar_set_text(GtkProgressBar* pbar, const char* text);
void gtk_progress_bar_set_show_text(GtkProgressBar* pbar, gboolean show_text);

GtkWidget* gtk_button_new_with_label(const char* label);
void gtk_button_set_label(GtkButton* button, const char* label);

GtkWidget* gtk_entry_new(void);
const char* gtk_entry_get_text(GtkEntry* entry);
void gtk_entry_set_text(GtkEntry* entry, const char* text);
void gtk_entry_set_placeholder_text(GtkEntry* entry, const char* text);
void gtk_entry_set_visibility(GtkEntry* entry, gboolean visible);

GtkWidget* gtk_spin_button_new_with_range(double min, double max, double step);
void gtk_spin_button_set_value(GtkSpinButton* spin, double value);
double gtk_spin_button_get_value(GtkSpinButton* spin);
int gtk_spin_button_get_value_as_int(GtkSpinButton* spin);
void gtk_spin_button_set_digits(GtkSpinButton* spin, guint digits);

GtkWidget* gtk_check_button_new_with_label(const char* label);
void gtk_toggle_button_set_active(GtkToggleButton* toggle_button, gboolean is_active);
gboolean gtk_toggle_button_get_active(GtkToggleButton* toggle_button);

GtkWidget* gtk_combo_box_text_new(void);
void gtk_combo_box_text_append(GtkComboBoxText* combo_box, const char* id, const char* text);
void gtk_combo_box_set_active(GtkComboBox* combo_box, int index_);
int gtk_combo_box_get_active(GtkComboBox* combo_box);
const char* gtk_combo_box_get_active_id(GtkComboBox* combo_box);
gboolean gtk_combo_box_set_active_id(GtkComboBox* combo_box, const char* active_id);

GtkWidget* gtk_scrolled_window_new(void* hadjustment, void* vadjustment);
void gtk_scrolled_window_set_policy(GtkScrolledWindow* scrolled_window, int hscrollbar_policy, int vscrollbar_policy);

GtkWidget* gtk_text_view_new(void);
void gtk_text_view_set_editable(GtkTextView* text_view, gboolean setting);
void gtk_text_view_set_cursor_visible(GtkTextView* text_view, gboolean setting);
void gtk_text_view_set_wrap_mode(GtkTextView* text_view, int wrap_mode);
void gtk_text_view_set_left_margin(GtkTextView* text_view, int left_margin);
void gtk_text_view_set_right_margin(GtkTextView* text_view, int right_margin);
GtkTextBuffer* gtk_text_view_get_buffer(GtkTextView* text_view);

void gtk_text_buffer_set_text(GtkTextBuffer* buffer, const char* text, int len);
void gtk_text_buffer_get_start_iter(GtkTextBuffer* buffer, GtkTextIter* iter);
void gtk_text_buffer_get_end_iter(GtkTextBuffer* buffer, GtkTextIter* iter);
char* gtk_text_buffer_get_text(GtkTextBuffer* buffer, const GtkTextIter* start, const GtkTextIter* end, gboolean include_hidden_chars);
void gtk_text_buffer_insert(GtkTextBuffer* buffer, GtkTextIter* iter, const char* text, int len);
void gtk_text_buffer_insert_markup(GtkTextBuffer* buffer, GtkTextIter* iter, const char* markup, int len);
GtkTextMark* gtk_text_buffer_create_mark(GtkTextBuffer* buffer, const char* mark_name, const GtkTextIter* where, gboolean left_gravity);
void gtk_text_buffer_move_mark(GtkTextBuffer* buffer, GtkTextMark* mark, const GtkTextIter* where);
void gtk_text_view_scroll_mark_onscreen(GtkTextView* text_view, GtkTextMark* mark);

GtkWidget* gtk_file_chooser_dialog_new(const char* title, GtkWindow* parent, int action, const char* first_button_text, ...);
int gtk_dialog_run(GtkDialog* dialog);
char* gtk_file_chooser_get_filename(GtkFileChooser* chooser);

void gtk_widget_show_all(GtkWidget* widget);
void gtk_widget_show(GtkWidget* widget);
void gtk_widget_hide(GtkWidget* widget);
void gtk_widget_destroy(GtkWidget* widget);
gboolean gtk_widget_get_visible(GtkWidget* widget);
void gtk_widget_set_sensitive(GtkWidget* widget, gboolean sensitive);
void gtk_widget_set_size_request(GtkWidget* widget, int width, int height);
void gtk_widget_set_hexpand(GtkWidget* widget, gboolean expand);
void gtk_widget_set_tooltip_text(GtkWidget* widget, const char* text);
void gtk_widget_grab_focus(GtkWidget* widget);
void* gtk_widget_get_style_context(GtkWidget* widget);
void gtk_style_context_add_class(void* context, const char* class_name);
void gtk_style_context_remove_class(void* context, const char* class_name);

GtkCssProvider* gtk_css_provider_new(void);
gboolean gtk_css_provider_load_from_data(GtkCssProvider* css_provider, const char* data, gssize length, GError** error);
GdkScreen* gdk_screen_get_default(void);
void gtk_style_context_add_provider_for_screen(GdkScreen* screen, GtkStyleProvider* provider, guint priority);

void* gdk_atom_intern_static_string(const char* atom_name);
GtkClipboard* gtk_clipboard_get(void* selection);
void gtk_clipboard_set_text(GtkClipboard* clipboard, const char* text, int len);

gulong g_signal_connect_data(gpointer instance, const char* detailed_signal, void* c_handler, gpointer data, void* destroy_data, int connect_flags);
guint g_idle_add(gboolean (*function)(gpointer data), gpointer data);
guint g_timeout_add(guint interval, gboolean (*function)(gpointer data), gpointer data);
char* g_markup_escape_text(const char* text, gssize length);
void g_free(gpointer mem);
void g_set_prgname(const char* prgname);
void g_set_application_name(const char* application_name);
} // extern "C"

// -----------------------------------------------------------------------------
// High-Contrast WCAG AAA CSS Styling (Immune to Ubuntu Yaru Light/Dark Overrides)
// -----------------------------------------------------------------------------
static const char* kStudioDarkCss = R"CSS(
* {
    text-shadow: none;
    -gtk-icon-shadow: none;
}
window, box, grid, paned, scrolledwindow, viewport, notebook, notebook > stack {
    background-color: #0E1525;
    background-image: none;
    color: #F8FAFC;
}
headerbar, .titlebar, headerbar box, .titlebar box {
    background-color: #091426;
    background-image: none;
    color: #F8FAFC;
    border-bottom: 1px solid #3B5B8A;
    box-shadow: none;
}
headerbar label, .titlebar label, headerbar .title, .titlebar .title {
    color: #F8FAFC;
    background-color: transparent;
    font-weight: 700;
}
headerbar button.titlebutton, .titlebar button.titlebutton {
    background-color: #1B2B44;
    background-image: none;
    color: #F8FAFC;
    border: 1px solid #4E6B94;
}
label {
    color: #F8FAFC;
    background-color: transparent;
    font-size: 10pt;
}
.header-strip {
    background-color: #091426;
    background-image: none;
    color: #FFFFFF;
    padding: 5px 8px;
    border-bottom: 2px solid #38BDF8;
}
.header-strip label {
    color: #FFFFFF;
}
.mode-strip {
    background-color: #102038;
    background-image: none;
    color: #FFFFFF;
    padding: 4px 8px;
    border-bottom: 1px solid #3B5B8A;
}
.mode-strip label {
    color: #FFFFFF;
    font-weight: 600;
}
.telemetry-strip {
    background-color: #0A1322;
    background-image: none;
    color: #F1F5F9;
    padding: 5px 8px;
    border-bottom: 1px solid #334E73;
    font-family: "Ubuntu Mono", "Monospace", monospace;
    font-size: 9.5pt;
}
.telemetry-chip {
    background-color: #152238;
    background-image: none;
    border: 1px solid #4A6894;
    border-radius: 6px;
    padding: 4px 8px;
}
.telemetry-chip label {
    color: #F1F5F9;
    font-family: "Ubuntu Mono", "Monospace", monospace;
    font-size: 9.5pt;
    font-weight: 600;
}
notebook > header {
    background-color: #0A111F;
    background-image: none;
    border-bottom: 2px solid #3B5278;
}
notebook > header tabs tab {
    background-color: #152035;
    background-image: none;
    color: #E2E8F0;
    border: 1px solid #334A6E;
    border-bottom: none;
    border-radius: 6px 6px 0 0;
    padding: 6px 14px;
    margin: 2px 2px 0 2px;
}
notebook > header tabs tab label {
    color: #E2E8F0;
    font-weight: 600;
}
notebook > header tabs tab:hover {
    background-color: #1E304F;
}
notebook > header tabs tab:checked {
    background-color: #1E3A5F;
    border-color: #38BDF8;
    border-bottom: 3px solid #38BDF8;
}
notebook > header tabs tab:checked label {
    color: #FFFFFF;
    font-weight: 700;
}
frame {
    background-color: transparent;
}
frame > border {
    background-color: #152034;
    background-image: none;
    border: 1.5px solid #4A658A;
    border-radius: 6px;
    padding: 4px;
}
frame > label {
    color: #7DD3FC;
    background-color: #0E1525;
    font-weight: 700;
    font-size: 10.5pt;
    padding: 0 6px;
}
entry, spinbutton, spinbutton entry {
    background-color: #070D17;
    background-image: none;
    color: #FFFFFF;
    caret-color: #38BDF8;
    border: 1.5px solid #5B78A3;
    border-radius: 5px;
    padding: 4px 7px;
    font-size: 10pt;
}
entry:focus, spinbutton:focus, spinbutton entry:focus {
    border-color: #38BDF8;
    box-shadow: 0 0 0 1px #38BDF8;
}
entry selection, textview text selection {
    background-color: #0284C7;
    color: #FFFFFF;
}
spinbutton button {
    background-color: #20314D;
    background-image: none;
    color: #FFFFFF;
    border: 1px solid #5B78A3;
    padding: 2px 6px;
}
spinbutton button:hover {
    background-color: #2E466E;
}
button, combobox button {
    background-color: #1F304B;
    background-image: none;
    color: #FFFFFF;
    border: 1.5px solid #5B78A3;
    border-radius: 5px;
    padding: 4px 10px;
    font-size: 9.5pt;
    font-weight: 600;
}
button label, combobox button label, combobox cellview {
    color: #FFFFFF;
}
button:hover, combobox button:hover {
    background-color: #2B4266;
    border-color: #7DD3FC;
}
button:active, combobox button:checked {
    background-color: #172740;
}
button:disabled {
    background-color: #141C2B;
    border-color: #2A3852;
    color: #7C8FA8;
}
button:disabled label {
    color: #7C8FA8;
}
button.primary-btn {
    background-color: #0369A1;
    border-color: #38BDF8;
    color: #FFFFFF;
    font-weight: 700;
}
button.primary-btn:hover {
    background-color: #0284C7;
}
button.danger-btn {
    background-color: #991B1B;
    border-color: #F87171;
    color: #FFFFFF;
    font-weight: 700;
}
button.danger-btn:hover {
    background-color: #B91C1C;
}
checkbutton {
    color: #F8FAFC;
    padding: 2px 4px;
}
checkbutton label {
    color: #F8FAFC;
    font-weight: 500;
}
checkbutton check {
    background-color: #070D17;
    background-image: none;
    border: 2px solid #7C96BA;
    border-radius: 3px;
    min-width: 15px;
    min-height: 15px;
}
checkbutton check:checked {
    background-color: #0284C7;
    border-color: #7DD3FC;
    color: #FFFFFF;
}
menu, popover {
    background-color: #131E33;
    background-image: none;
    color: #FFFFFF;
    border: 1.5px solid #5B78A3;
}
menuitem {
    background-color: #131E33;
    background-image: none;
    color: #FFFFFF;
    padding: 5px 10px;
}
menuitem label {
    color: #FFFFFF;
}
menuitem:hover {
    background-color: #0369A1;
    color: #FFFFFF;
}
textview, textview text {
    background-color: #0B1220;
    background-image: none;
    color: #F8FAFC;
    caret-color: #38BDF8;
    font-family: "Ubuntu", "Sans", sans-serif;
    font-size: 10.5pt;
}
.mono-view, .mono-view text {
    font-family: "Ubuntu Mono", "Monospace", monospace;
    font-size: 9.8pt;
}
.chat-frame {
    border: 1.5px solid #3B5278;
    border-radius: 6px;
}
.input-frame {
    border: 2px solid #5B78A3;
    border-radius: 6px;
}
scrolledwindow {
    border: none;
}
progressbar trough {
    background-color: #1E293B;
    background-image: none;
    border: 1px solid #4A6894;
    border-radius: 4px;
    min-height: 12px;
}
progressbar progress {
    background-color: #0284C7;
    background-image: none;
    border-radius: 3px;
    min-height: 12px;
}
progressbar text {
    color: #FFFFFF;
    font-size: 9pt;
    font-weight: 700;
    font-family: "Ubuntu Mono", monospace;
}
scrollbar trough {
    background-color: #0B1220;
}
scrollbar slider {
    background-color: #4A658A;
    border-radius: 4px;
    min-width: 8px;
    min-height: 24px;
}
scrollbar slider:hover {
    background-color: #7DD3FC;
}
.status-strip {
    background-color: #061410;
    background-image: none;
    color: #6EE7B7;
    padding: 5px 10px;
    border-top: 1.5px solid #1E5A3E;
}
.status-strip label {
    color: #6EE7B7;
    font-family: "Ubuntu Mono", monospace;
    font-size: 9.5pt;
    font-weight: 700;
}
.driver-warn-box {
    background-color: #2A1B05;
    background-image: none;
    color: #FEF08A;
    border: 2px solid #F59E0B;
    border-radius: 6px;
    padding: 8px 12px;
}
.driver-warn-box label {
    color: #FEF08A;
    font-weight: 600;
}
)CSS";

static const char* kStudioLightCss = R"CSS(
* {
    text-shadow: none;
    -gtk-icon-shadow: none;
}
window, box, grid, paned, scrolledwindow, viewport, notebook, notebook > stack {
    background-color: #ECEFF4;
    background-image: none;
    color: #0A0F1A;
}
headerbar, .titlebar, headerbar box, .titlebar box {
    background-color: #D8E2EE;
    background-image: none;
    color: #0A0F1A;
    border-bottom: 1px solid #94A3B8;
    box-shadow: none;
}
headerbar label, .titlebar label, headerbar .title, .titlebar .title {
    color: #0A0F1A;
    background-color: transparent;
    font-weight: 700;
}
headerbar button.titlebutton, .titlebar button.titlebutton {
    background-color: #FFFFFF;
    background-image: none;
    color: #0A0F1A;
    border: 1px solid #64748B;
}
label {
    color: #0A0F1A;
    background-color: transparent;
    font-size: 10pt;
}
.header-strip {
    background-color: #D8E2EE;
    background-image: none;
    color: #0A0F1A;
    padding: 5px 8px;
    border-bottom: 2px solid #0369A1;
}
.header-strip label {
    color: #0A0F1A;
    font-weight: 600;
}
.mode-strip {
    background-color: #E2E9F2;
    background-image: none;
    color: #0A0F1A;
    padding: 4px 8px;
    border-bottom: 1px solid #94A3B8;
}
.mode-strip label {
    color: #0A0F1A;
    font-weight: 600;
}
.telemetry-strip {
    background-color: #E6ECF4;
    background-image: none;
    color: #0A0F1A;
    padding: 5px 8px;
    border-bottom: 1px solid #94A3B8;
    font-family: "Ubuntu Mono", "Monospace", monospace;
    font-size: 9.5pt;
}
.telemetry-chip {
    background-color: #FFFFFF;
    background-image: none;
    border: 1.5px solid #64748B;
    border-radius: 6px;
    padding: 4px 8px;
}
.telemetry-chip label {
    color: #0A0F1A;
    font-family: "Ubuntu Mono", "Monospace", monospace;
    font-size: 9.5pt;
    font-weight: 600;
}
notebook > header {
    background-color: #D8E0EA;
    background-image: none;
    border-bottom: 2px solid #64748B;
}
notebook > header tabs tab {
    background-color: #E2E8F0;
    background-image: none;
    color: #1E293B;
    border: 1px solid #64748B;
    border-bottom: none;
    border-radius: 6px 6px 0 0;
    padding: 6px 14px;
    margin: 2px 2px 0 2px;
}
notebook > header tabs tab label {
    color: #1E293B;
    font-weight: 600;
}
notebook > header tabs tab:checked {
    background-color: #FFFFFF;
    border-color: #0369A1;
    border-bottom: 3px solid #0369A1;
}
notebook > header tabs tab:checked label {
    color: #0A0F1A;
    font-weight: 700;
}
frame {
    background-color: transparent;
}
frame > border {
    background-color: #FFFFFF;
    background-image: none;
    border: 1.5px solid #64748B;
    border-radius: 6px;
    padding: 4px;
}
frame > label {
    color: #0B4F8A;
    background-color: #ECEFF4;
    font-weight: 700;
    font-size: 10.5pt;
    padding: 0 6px;
}
entry, spinbutton, spinbutton entry {
    background-color: #FFFFFF;
    background-image: none;
    color: #0A0F1A;
    caret-color: #0369A1;
    border: 1.5px solid #475569;
    border-radius: 5px;
    padding: 4px 7px;
    font-size: 10pt;
}
entry:focus, spinbutton:focus, spinbutton entry:focus {
    border-color: #0369A1;
    box-shadow: 0 0 0 1px #0369A1;
}
entry selection, textview text selection {
    background-color: #0369A1;
    color: #FFFFFF;
}
spinbutton button {
    background-color: #E2E8F0;
    background-image: none;
    color: #0A0F1A;
    border: 1px solid #475569;
    padding: 2px 6px;
}
spinbutton button:hover {
    background-color: #CBD5E1;
}
button, combobox button {
    background-color: #FFFFFF;
    background-image: none;
    color: #0A0F1A;
    border: 1.5px solid #475569;
    border-radius: 5px;
    padding: 4px 10px;
    font-size: 9.5pt;
    font-weight: 600;
}
button label, combobox button label, combobox cellview {
    color: #0A0F1A;
}
button:hover, combobox button:hover {
    background-color: #E2E8F0;
    border-color: #0369A1;
}
button:disabled {
    background-color: #E2E8F0;
    border-color: #94A3B8;
    color: #64748B;
}
button:disabled label {
    color: #64748B;
}
button.primary-btn {
    background-color: #0369A1;
    border-color: #075985;
    color: #FFFFFF;
    font-weight: 700;
}
button.primary-btn label {
    color: #FFFFFF;
}
button.primary-btn:hover {
    background-color: #0284C7;
}
button.danger-btn {
    background-color: #B91C1C;
    border-color: #7F1D1D;
    color: #FFFFFF;
    font-weight: 700;
}
button.danger-btn label {
    color: #FFFFFF;
}
button.danger-btn:hover {
    background-color: #DC2626;
}
checkbutton {
    color: #0A0F1A;
    padding: 2px 4px;
}
checkbutton label {
    color: #0A0F1A;
    font-weight: 500;
}
checkbutton check {
    background-color: #FFFFFF;
    background-image: none;
    border: 2px solid #334155;
    border-radius: 3px;
    min-width: 15px;
    min-height: 15px;
}
checkbutton check:checked {
    background-color: #0369A1;
    border-color: #0369A1;
    color: #FFFFFF;
}
menu, popover {
    background-color: #FFFFFF;
    background-image: none;
    color: #0A0F1A;
    border: 1.5px solid #475569;
}
menuitem {
    background-color: #FFFFFF;
    background-image: none;
    color: #0A0F1A;
    padding: 5px 10px;
}
menuitem label {
    color: #0A0F1A;
}
menuitem:hover {
    background-color: #0369A1;
    color: #FFFFFF;
}
menuitem:hover label {
    color: #FFFFFF;
}
textview, textview text {
    background-color: #FFFFFF;
    background-image: none;
    color: #0A0F1A;
    caret-color: #0369A1;
    font-family: "Ubuntu", "Sans", sans-serif;
    font-size: 10.5pt;
}
.mono-view, .mono-view text {
    font-family: "Ubuntu Mono", "Monospace", monospace;
    font-size: 9.8pt;
}
.chat-frame {
    border: 1.5px solid #64748B;
    border-radius: 6px;
}
.input-frame {
    border: 2px solid #334155;
    border-radius: 6px;
}
scrolledwindow {
    border: none;
}
progressbar trough {
    background-color: #CBD5E1;
    background-image: none;
    border: 1px solid #475569;
    border-radius: 4px;
    min-height: 12px;
}
progressbar progress {
    background-color: #0284C7;
    background-image: none;
    border-radius: 3px;
    min-height: 12px;
}
progressbar text {
    color: #0A0F1A;
    font-size: 9.5pt;
    font-weight: 700;
    font-family: "Ubuntu Mono", monospace;
}
scrollbar trough {
    background-color: #E2E8F0;
}
scrollbar slider {
    background-color: #64748B;
    border-radius: 4px;
    min-width: 8px;
    min-height: 24px;
}
.status-strip {
    background-color: #DCFCE7;
    background-image: none;
    color: #064E23;
    padding: 5px 10px;
    border-top: 1.5px solid #15803D;
}
.status-strip label {
    color: #064E23;
    font-family: "Ubuntu Mono", monospace;
    font-size: 9.5pt;
    font-weight: 700;
}
.driver-warn-box {
    background-color: #FEF3C7;
    background-image: none;
    color: #78350F;
    border: 2px solid #B45309;
    border-radius: 6px;
    padding: 8px 12px;
}
.driver-warn-box label {
    color: #78350F;
    font-weight: 600;
}
)CSS";

static const char* kPascalGuideText = R"GUIDE(⚠️ MANDATORY NVIDIA PASCAL (sm_61) DRIVER REQUIREMENT
═══════════════════════════════════════════════════════════════════════════
1. Current NVIDIA drivers (590+ / R595+) WILL NOT WORK with Pascal (sm_61).
   You MUST use CUDA 12.8 or 12.9 (< 13.0).

2. Multi-GPU GeForce GTX / Titan (GTX 1070, GTX 1080, GTX 1080 Ti, Titan Xp)
   MUST use nvdriver to enable direct BAR1 P2P:
     • Linux   : https://github.com/nvdriver/nvdriver
     • Windows : https://github.com/nvdriver/nvdriver-windows
   Hardware-verified on dual GTX 1080 Ti running Qwen4-35B-A3B-Pascal-GP102-sFNX-Race
   at >110 tok/s in Q4.

3. Factory NVIDIA 580 LTS drivers are supported ONLY for Quadro / Tesla cards
   (P4000, P5000, P6000, P40) or single-GPU Pascal setups.

⚡ INKLING 2 PASCAL STUDIO (GP104 & GP102 · sm_61 · DSpark)
═══════════════════════════════════════════════════════════════════════════
• Zero Electron, zero Node.js, zero libgtk-3-dev headers required.
• Strict Intel Ivy Bridge (Xeon E5 v2+) host ISA: 0 AVX2/FMA/BMI2/AVX-512.
• Connects to OpenAI HTTP frontend on http://127.0.0.1:8098 (never collides
  with Q4R on :8099). Browser Studio UI is also live at that exact URL.
• Inkling-2 Reasoning Effort Map:
    none (0.0) · minimal (0.1) · low (0.2) · medium (0.7)
    high (0.9) · xhigh (0.99) · max (0.99)
• Shortcuts: Enter = Send | Shift+Enter = Newline
• Agent Bus Sidecar: Click 📡 Sidecar or 🪟 Pop Out for live O(1) stat()
  Agent Bus monitoring & flock-safe messaging.
• Local data: ~/.local/share/inkling-studio/ (or $XDG_DATA_HOME/inkling-studio)
)GUIDE";

// -----------------------------------------------------------------------------
// Data Structures: Config, Advanced Settings, Telemetry, VRAM Fit, Driver Audit
// -----------------------------------------------------------------------------
struct GuiConfig {
    std::string host = "127.0.0.1";
    int port = 8098;
    std::string model = "auto";
    std::string title = "⚡ Inkling 2 Pascal Studio";
    std::string ctl_script;
    std::string api_key;
    std::string bus_file;
    bool start_pinned = false;
};

struct AdvancedSettings {
    // 1. Model & Speculation
    std::string model_path = "models/Inkling-2-Mini/Inkling-2-Mini-P6000-Optimum.gguf";
    double model_size_gib = 19.62;
    bool dspark_enabled = true;
    std::string dspark_path = "models/Inkling-2-Mini/dspark-Inkling-2-Mini-Z420-Q8_0.gguf";
    int dspark_block = 8;
    double dspark_p_min = 0.0;
    double dspark_p_cum = 0.45;
    int min_drafts = 1;
    std::string dspark_w1_vram = "auto";
    bool dspark_graphs = true;
    bool vhead_6p2 = true;
    int dspark_fasthead = 0;
    int loop_passes = 0;
    bool suffix_spec = true;
    bool adaptive_blk = true;
    bool prefix_cache = true;
    bool cuda_graphs = true;
    bool phase_trace = false;

    // 2. Context & KV
    int max_ctx = 262144;
    bool kv8 = false;
    int batch_lanes = 1;
    int pf_c = 128;

    // 3. Sampling & Decoding (verified 100% 1-shot coding accuracy recipe)
    double temperature = 0.0;
    double think_temp = 0.6;
    double ans_temp = 0.0;
    double dyntemp_range = 0.0;
    double dyntemp_exp = 1.0;
    double think_loop_boost = 0.25;
    int think_loop_window = 8192;
    double think_novelty_min = 0.28;
    int think_novelty_grace = 1024;
    double top_p = 0.95;
    int top_k = 0;
    double min_p = 0.0;
    double repeat_penalty = 1.0;
    double presence_penalty = 0.0;
    double frequency_penalty = 0.0;
    int penalty_last_n = 4096;
    int max_tokens = 32768;
    int thinking_budget = 24576;
    long long seed = 0;
    std::string stop_seqs;
    bool tool_calling = true;
    bool structured_json = false;

    // 4. Pascal Hardware & P2P
    std::string gpu_mask = "0,1";
    int ncard = 2;
    int card_vram_mib = 24576;
    std::string transport = "auto";
    bool ring_f32 = false;
    int gpu_reserve_mib = 1536;
    double expert_ram_gib = -1.0;
    bool arena = false;
    std::string route_profile;
    std::string host = "127.0.0.1";
    int port = 8098;
    std::string api_key;
};

struct VramFitResult {
    bool fits = true;
    int weights_mib = 0;
    int kv_mib = 0;
    int dspark_mib = 0;
    int workspace_mib = 340;
    int total_used_mib = 0;
    int free_after_mib = 0;
    double used_pct = 0.0;
    std::string mode;
};

struct GpuReading {
    int index = 0;
    std::string name;
    int used_mib = 0;
    int total_mib = 0;
    int temp_c = 0;
    double watts = 0.0;
    std::string driver_ver;
};

struct DriverAudit {
    std::string status = "ok"; // ok | warn | error
    std::string badge;
    std::string driver_ver;
    std::string cuda_ver;
    bool is_nvdriver = false;
    std::string summary;
};

struct BusEnvelope {
    long long seq = 0;
    std::string ts;
    std::string from;
    std::string to;
    std::string kind;
    std::string thread_id;
    std::string body;
};

struct BusPaneWidgets {
    GtkWidget* root_box     = nullptr;
    GtkWidget* header_label = nullptr;
    GtkWidget* filter_combo = nullptr;
    GtkWidget* text_view    = nullptr;
    GtkTextBuffer* text_buf = nullptr;
    GtkTextMark* end_mark   = nullptr;
    GtkWidget* post_entry   = nullptr;
};

struct ChatMessage {
    std::string role;
    std::string content;
};

struct HealthInfo {
    bool ready = false;
    bool loaded = false;
    bool kv8 = false;
    bool dspark_enabled = false;
    std::string model;
    std::string transport;
    std::string driver;
    long long max_context = 0;
    int loop_passes = 3;
    int n_virt = 48;
    double tg_tps = 0.0;
    double pp_tps = 0.0;
    double dspark_acc = 0.0;
    double dspark_tok_per_rd = 0.0;
};

struct PresetOption {
    const char* id;
    const char* label;
};

static constexpr PresetOption kPresets[] = {
    {"2xp6000-pf-opt",   "2x Quadro P6000/P40 (48G) · Kraken Wave 2 Loop-Aware PF-Optimum + DSpark (262K)"},
    {"2xp6000-pf-q4_1",  "2x Quadro P6000/P40 (48G) · Kraken Wave 2 PF-Q4_1 + DSpark (262K)"},
    {"2xp6000-pf-q8_0",  "2x Quadro P6000/P40 (48G) · Kraken Wave 2 PF-Q8_0 + DSpark (131K)"},
    {"2xp6000-opt",      "2x Quadro P6000/P40 (48G) · P6000-Optimum + DSpark (262K)"},
    {"2xp6000-q8_0",     "2x Quadro P6000/P40 (48G) · Pure Q8_0 + DSpark (131K)"},
    {"2xp6000-q4_1",     "2x Quadro P6000/P40 (48G) · GP104-Q4_1 + DSpark (262K)"},
    {"1xp6000-opt",      "1x Quadro P6000/P40 (24G) · P6000-Optimum + KV8 (64K)"},
    {"2xp5000-q8_0",     "2x Quadro P5000 (32G) · Pure Q8_0 + KV8 + DSpark (32K)"},
    {"1xp5000-q4_0",     "1x Quadro P5000 (16G) · GP104-Q4_0 + ExpertCache (32K)"},
    {"2x1080ti-pf-q4_1", "2x GTX 1080 Ti / Titan Xp · Kraken Wave 2 PF-Q4_1 + DSpark (64K, nvdriver)"},
    {"2x1080ti-q4_1",    "2x GTX 1080 Ti / Titan Xp · GP104-Q4_1 + DSpark (64K, nvdriver)"},
    {"4x8gb-gp104-q4_1", "4x 8GB GP104 (1070/1080/P4000) · GP104-Q4_1 + DSpark (64K)"},
    {"2x8gb-gp104-q4_0", "2x 8GB GP104 (1070/1080/P4000) · GP104-Q4_0 + ExpertCache (32K)"},
};
static constexpr int kNumPresets = static_cast<int>(sizeof(kPresets) / sizeof(kPresets[0]));

struct EffortOption {
    const char* key;
    const char* label;
    double value;
};

static constexpr EffortOption kEfforts[] = {
    {"none",    "Effort: none (0.0)",    0.0},
    {"minimal", "Effort: minimal (0.1)", 0.1},
    {"low",     "Effort: low (0.2)",     0.2},
    {"medium",  "Effort: medium (0.7)",  0.7},
    {"high",    "Effort: high (0.9)",    0.9},
    {"xhigh",   "Effort: xhigh (0.99)",  0.99},
    {"max",     "Effort: max (0.99)",    0.99},
};
static constexpr int kNumEfforts = static_cast<int>(sizeof(kEfforts) / sizeof(kEfforts[0]));

struct AdvWidgets {
    // VRAM Fit Meter
    GtkWidget* vram_bar = nullptr;
    GtkWidget* vram_lbl = nullptr;

    // 1. Model & Speculation
    GtkWidget* model_entry = nullptr;
    GtkWidget* model_size_combo = nullptr;
    GtkWidget* dspark_check = nullptr;
    GtkWidget* dspark_entry = nullptr;
    GtkWidget* dblock_spin = nullptr;
    GtkWidget* pmin_spin = nullptr;
    GtkWidget* pcum_spin = nullptr;
    GtkWidget* mindraft_spin = nullptr;
    GtkWidget* w1vram_combo = nullptr;
    GtkWidget* dsgraphs_check = nullptr;
    GtkWidget* vhead6p2_check = nullptr;
    GtkWidget* loops_spin = nullptr;
    GtkWidget* suffix_check = nullptr;
    GtkWidget* adaptblk_check = nullptr;
    GtkWidget* pcache_check = nullptr;
    GtkWidget* graphs_check = nullptr;
    GtkWidget* phase_check = nullptr;

    // 2. Context & KV
    GtkWidget* ctx_combo = nullptr;
    GtkWidget* kv_combo = nullptr;
    GtkWidget* batch_spin = nullptr;
    GtkWidget* pfc_combo = nullptr;

    // 3. Sampling & Decoding
    GtkWidget* temp_spin = nullptr;
    GtkWidget* ttemp_spin = nullptr;
    GtkWidget* atemp_spin = nullptr;
    GtkWidget* dynrange_spin = nullptr;
    GtkWidget* dynexp_spin = nullptr;
    GtkWidget* lboost_spin = nullptr;
    GtkWidget* lwin_spin = nullptr;
    GtkWidget* nmin_spin = nullptr;
    GtkWidget* ngrace_spin = nullptr;
    GtkWidget* topp_spin = nullptr;
    GtkWidget* topk_spin = nullptr;
    GtkWidget* minp_spin = nullptr;
    GtkWidget* rep_spin = nullptr;
    GtkWidget* pres_spin = nullptr;
    GtkWidget* freq_spin = nullptr;
    GtkWidget* lastn_spin = nullptr;
    GtkWidget* maxtok_spin = nullptr;
    GtkWidget* tbudget_spin = nullptr;
    GtkWidget* seed_spin = nullptr;
    GtkWidget* stop_entry = nullptr;
    GtkWidget* tools_check = nullptr;
    GtkWidget* json_check = nullptr;

    // 4. Pascal Hardware & P2P
    GtkWidget* gpumask_entry = nullptr;
    GtkWidget* ncard_combo = nullptr;
    GtkWidget* cardvram_combo = nullptr;
    GtkWidget* transport_combo = nullptr;
    GtkWidget* ringf32_check = nullptr;
    GtkWidget* reserve_spin = nullptr;
    GtkWidget* expram_spin = nullptr;
    GtkWidget* arena_check = nullptr;
    GtkWidget* route_entry = nullptr;
    GtkWidget* host_entry = nullptr;
    GtkWidget* port_spin = nullptr;
    GtkWidget* apikey_entry = nullptr;
};

struct AppState {
    GuiConfig cfg;
    AdvancedSettings adv;

    GtkCssProvider* css_provider = nullptr;
    GtkWidget* window           = nullptr;
    GtkWidget* notebook         = nullptr;
    GtkWidget* main_paned       = nullptr;
    GtkWidget* effort_combo     = nullptr;
    GtkWidget* show_think_check = nullptr;
    GtkWidget* sidecar_btn      = nullptr;
    GtkWidget* popout_btn       = nullptr;
    GtkWidget* pin_btn          = nullptr;
    GtkWidget* theme_btn        = nullptr;
    GtkWidget* mode_combo       = nullptr;
    GtkWidget* apply_mode_btn   = nullptr;
    GtkWidget* stop_srv_btn     = nullptr;

    // Ornith-style Hardware Telemetry Strip
    GtkWidget* gpu0_bar         = nullptr;
    GtkWidget* gpu0_lbl         = nullptr;
    GtkWidget* gpu1_box         = nullptr;
    GtkWidget* gpu1_bar         = nullptr;
    GtkWidget* gpu1_lbl         = nullptr;
    GtkWidget* drv_badge_lbl    = nullptr;
    GtkWidget* speed_lbl        = nullptr;
    GtkWidget* dspark_lbl       = nullptr;

    // Chat Tab
    GtkWidget* chat_view        = nullptr;
    GtkTextBuffer* chat_buf     = nullptr;
    GtkTextMark* end_mark       = nullptr;
    GtkWidget* input_view       = nullptr;
    GtkTextBuffer* input_buf    = nullptr;
    GtkWidget* send_btn         = nullptr;
    GtkWidget* stop_btn         = nullptr;

    // Advanced Settings Tab
    AdvWidgets adv_w;

    // System Prompt Tab
    GtkWidget* sys_view         = nullptr;
    GtkTextBuffer* sys_buf      = nullptr;

    // Guide & Driver Check Tab
    GtkWidget* driver_live_lbl  = nullptr;

    // Footer Status
    GtkWidget* status_label     = nullptr;

    // Sidecar / Pop-out Agent Bus
    BusPaneWidgets sidecar;
    BusPaneWidgets popout;
    GtkWidget* popout_win       = nullptr;
    bool sidecar_visible        = false;
    int saved_compact_w         = 860;
    int saved_compact_h         = 780;

    std::string resolved_ctl;
    bool pinned                 = false;
    bool dark_theme             = true;
    int initial_tab             = 0;
    bool mode_synced            = false;
    bool applying_adv           = false;
    std::atomic<bool> generating{false};
    std::atomic<bool> cancel_gen{false};
    std::atomic<bool> switching{false};

    std::mutex mu;
    std::vector<ChatMessage> history;
    size_t history_window_start = 0;
    std::string last_reply;
    std::string detected_model;
    long long detected_ctx      = 0;
    std::string last_speed_str  = "Ready";
    double last_dspark_acc      = 0.0;
    double last_dspark_tprd     = 0.0;

    std::vector<BusEnvelope> bus_msgs;
    time_t bus_last_mtime       = 0;
    off_t bus_last_size         = -1;
    bool bus_ever_loaded        = false;
};

static AppState g_app;

// -----------------------------------------------------------------------------
// String, XDG & Persistence Helpers
// -----------------------------------------------------------------------------
static std::string to_lower_ascii(std::string s) {
    for (char& c : s) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    return s;
}

static std::string trim_ws(const std::string& s) {
    size_t b = 0;
    while (b < s.size() && std::isspace(static_cast<unsigned char>(s[b]))) ++b;
    size_t e = s.size();
    while (e > b && std::isspace(static_cast<unsigned char>(s[e - 1]))) --e;
    return s.substr(b, e - b);
}

static std::string xdg_data_dir() {
    if (const char* xdg = std::getenv("XDG_DATA_HOME"); xdg && xdg[0] != '\0') {
        return std::string(xdg) + "/inkling-studio";
    }
    const char* home = std::getenv("HOME");
    std::string base = (home && home[0] != '\0') ? std::string(home) : "/tmp";
    return base + "/.local/share/inkling-studio";
}

static void ensure_dir_recursive(const std::string& dir) {
    size_t slash = dir.find('/', 1);
    while (slash != std::string::npos) {
        mkdir(dir.substr(0, slash).c_str(), 0755);
        slash = dir.find('/', slash + 1);
    }
    mkdir(dir.c_str(), 0755);
}

static std::string system_prompt_path() { return xdg_data_dir() + "/system_prompt.txt"; }
static std::string history_path()       { return xdg_data_dir() + "/chat_history.jsonl"; }
static std::string custom_profile_path(){ return xdg_data_dir() + "/custom_profile.json"; }

static const char* kDefaultSysPrompt =
    "You are Inkling-2-Mini running locally on NVIDIA Pascal sm_61 GPUs via sfnx-inkling2-pascal. "
    "Be accurate, concise, and direct.";

static std::string load_system_prompt() {
    ensure_dir_recursive(xdg_data_dir());
    std::ifstream in(system_prompt_path());
    if (!in.good()) {
        std::ofstream seed(system_prompt_path(), std::ios::trunc);
        seed << kDefaultSysPrompt << "\n";
        return kDefaultSysPrompt;
    }
    std::ostringstream ss;
    ss << in.rdbuf();
    std::string out = trim_ws(ss.str());
    return out.empty() ? std::string(kDefaultSysPrompt) : out;
}

static void save_system_prompt(const std::string& text) {
    ensure_dir_recursive(xdg_data_dir());
    std::ofstream out(system_prompt_path(), std::ios::trunc);
    out << text;
}

static std::string current_timestamp() {
    std::time_t now = std::time(nullptr);
    struct tm tm_now{};
    localtime_r(&now, &tm_now);
    char buf[64];
    std::strftime(buf, sizeof(buf), "%Y-%m-%d %H:%M", &tm_now);
    return buf;
}

static void append_history_jsonl(const std::string& role, const std::string& content) {
    ensure_dir_recursive(xdg_data_dir());
    std::ofstream out(history_path(), std::ios::app);
    out << "{\"ts\":\"" << current_timestamp() << "\",\"role\":\"" << mjson::escape_string(role)
        << "\",\"content\":\"" << mjson::escape_string(content) << "\"}\n";
}

static std::vector<ChatMessage> load_recent_history(size_t max_msgs = 12) {
    ensure_dir_recursive(xdg_data_dir());
    std::ifstream in(history_path());
    std::vector<ChatMessage> all;
    std::string line;
    while (std::getline(in, line)) {
        mjson::Value root;
        if (mjson::parse(line, root) && root.is_object()) {
            std::string role = root.get("role") ? root.get("role")->as_string() : "";
            std::string content = root.get("content") ? root.get("content")->as_string() : "";
            if (!role.empty() && !content.empty()) all.push_back({role, content});
        }
    }
    if (all.size() > max_msgs) {
        all.erase(all.begin(), all.end() - static_cast<ptrdiff_t>(max_msgs));
    }
    return all;
}

// -----------------------------------------------------------------------------
// Analytical VRAM Fit Meter & Custom Profile Serialization
// -----------------------------------------------------------------------------
static VramFitResult compute_vram_fit(const AdvancedSettings& a) {
    VramFitResult r;
    const int ncard = std::max(1, a.ncard);
    const double weights_card = std::max(0.0, (a.model_size_gib - 0.48) * 1024.0 / static_cast<double>(ncard));
    const double kv_dim = 1024.0 / static_cast<double>(ncard);
    const double bpe = a.kv8 ? 1.03125 : 2.0;
    const double kv_card = (40.0 * 1040.0 * kv_dim * 2.0 * bpe +
                            8.0 * static_cast<double>(a.max_ctx) * kv_dim * 2.0 * bpe) /
                           (1024.0 * 1024.0);
    const double ds_card = a.dspark_enabled ? (335.0 / static_cast<double>(ncard) + 45.0) : 0.0;
    const double work_card = 340.0;
    const double spill = (a.expert_ram_gib > 0.0) ? (a.expert_ram_gib * 1024.0 / static_cast<double>(ncard)) : 0.0;
    const double eff_w = std::max(weights_card - spill, weights_card * 0.25);

    r.weights_mib = static_cast<int>(std::llround(eff_w));
    r.kv_mib = static_cast<int>(std::llround(kv_card));
    r.dspark_mib = static_cast<int>(std::llround(ds_card));
    r.workspace_mib = static_cast<int>(work_card);
    r.total_used_mib = r.weights_mib + r.kv_mib + r.dspark_mib + r.workspace_mib;
    r.free_after_mib = a.card_vram_mib - r.total_used_mib;
    r.used_pct = std::min(100.0, std::max(0.0, 100.0 * static_cast<double>(r.total_used_mib) /
                                                   static_cast<double>(std::max(1, a.card_vram_mib))));

    const int usable = std::max(512, a.card_vram_mib - a.gpu_reserve_mib);
    if (r.total_used_mib <= usable) {
        r.fits = true;
        if (a.expert_ram_gib > 0.0) {
            char buf[64];
            std::snprintf(buf, sizeof(buf), "ExpertCache (%.1f GiB RAM)", a.expert_ram_gib);
            r.mode = buf;
        } else {
            r.mode = "100% VRAM";
        }
    } else {
        const double need_ram = static_cast<double>((r.total_used_mib - usable) * ncard) / 1024.0 + 0.5;
        if (need_ram <= a.model_size_gib * 0.72) {
            r.fits = true;
            char buf[64];
            std::snprintf(buf, sizeof(buf), "Auto ExpertCache (~%.1f GiB RAM)", need_ram);
            r.mode = buf;
        } else {
            r.fits = false;
            r.mode = "OVER VRAM — lower ctx/quant or add GPUs";
        }
    }
    return r;
}

static std::string serialize_custom_profile_json(const AdvancedSettings& a) {
    std::ostringstream os;
    os << std::fixed << std::setprecision(3);
    os << "{\n"
       << "  \"id\": \"custom-studio\",\n"
       << "  \"label\": \"Custom Inkling 2 Studio Profile\",\n"
       << "  \"exe\": \"bin/sfnx-inkling\",\n"
       << "  \"model\": \"" << mjson::escape_string(a.model_path) << "\",\n"
       << "  \"model_size_gib\": " << a.model_size_gib << ",\n"
       << "  \"dspark_enabled\": " << (a.dspark_enabled ? "true" : "false") << ",\n"
       << "  \"dspark\": \"" << mjson::escape_string(a.dspark_path) << "\",\n"
       << "  \"dspark_block\": " << a.dspark_block << ",\n"
       << "  \"dspark_p_min\": " << a.dspark_p_min << ",\n"
       << "  \"dspark_p_cum\": " << a.dspark_p_cum << ",\n"
       << "  \"min_drafts\": " << a.min_drafts << ",\n"
       << "  \"dspark_w1_vram\": \"" << mjson::escape_string(a.dspark_w1_vram) << "\",\n"
       << "  \"dspark_graphs\": " << (a.dspark_graphs ? "true" : "false") << ",\n"
       << "  \"vhead_6p2\": " << (a.vhead_6p2 ? "true" : "false") << ",\n"
       << "  \"dspark_fasthead\": " << a.dspark_fasthead << ",\n"
       << "  \"loop_passes\": " << a.loop_passes << ",\n"
       << "  \"suffix_spec\": " << (a.suffix_spec ? "true" : "false") << ",\n"
       << "  \"adaptive_blk\": " << (a.adaptive_blk ? "true" : "false") << ",\n"
       << "  \"prefix_cache\": " << (a.prefix_cache ? "true" : "false") << ",\n"
       << "  \"cuda_graphs\": " << (a.cuda_graphs ? "true" : "false") << ",\n"
       << "  \"phase_trace\": " << (a.phase_trace ? "true" : "false") << ",\n"
       << "  \"max_ctx\": " << a.max_ctx << ",\n"
       << "  \"kv8\": " << (a.kv8 ? "true" : "false") << ",\n"
       << "  \"batch_lanes\": " << a.batch_lanes << ",\n"
       << "  \"pf_c\": " << a.pf_c << ",\n"
       << "  \"ncard\": " << a.ncard << ",\n"
       << "  \"card_vram_mib\": " << a.card_vram_mib << ",\n"
       << "  \"cuda_visible_devices\": \"" << mjson::escape_string(a.gpu_mask) << "\",\n"
       << "  \"p2p_mode\": \"" << mjson::escape_string(a.transport) << "\",\n"
       << "  \"ring_f32\": " << (a.ring_f32 ? "true" : "false") << ",\n"
       << "  \"gpu_reserve_mib\": " << a.gpu_reserve_mib << ",\n"
       << "  \"expert_ram_gib\": " << a.expert_ram_gib << ",\n"
       << "  \"arena\": " << (a.arena ? "true" : "false") << ",\n"
       << "  \"route_profile\": \"" << mjson::escape_string(a.route_profile) << "\",\n"
       << "  \"host\": \"" << mjson::escape_string(a.host) << "\",\n"
       << "  \"port\": " << a.port << ",\n"
       << "  \"max_tokens\": " << a.max_tokens << ",\n"
       << "  \"thinking_budget_tokens\": " << a.thinking_budget << ",\n"
       << "  \"stop_seqs\": \"" << mjson::escape_string(a.stop_seqs) << "\",\n"
       << "  \"tool_calling\": " << (a.tool_calling ? "true" : "false") << ",\n"
       << "  \"structured_json\": " << (a.structured_json ? "true" : "false") << ",\n"
       << "  \"sampling\": {\n"
       << "    \"temperature\": " << a.temperature << ",\n"
       << "    \"think_temperature\": " << a.think_temp << ",\n"
       << "    \"answer_temperature\": " << a.ans_temp << ",\n"
       << "    \"dyntemp_range\": " << a.dyntemp_range << ",\n"
       << "    \"dyntemp_exp\": " << a.dyntemp_exp << ",\n"
       << "    \"think_loop_boost\": " << a.think_loop_boost << ",\n"
       << "    \"think_loop_window\": " << a.think_loop_window << ",\n"
       << "    \"think_novelty_min\": " << a.think_novelty_min << ",\n"
       << "    \"think_novelty_grace\": " << a.think_novelty_grace << ",\n"
       << "    \"top_p\": " << a.top_p << ",\n"
       << "    \"top_k\": " << a.top_k << ",\n"
       << "    \"min_p\": " << a.min_p << ",\n"
       << "    \"repeat_penalty\": " << a.repeat_penalty << ",\n"
       << "    \"presence_penalty\": " << a.presence_penalty << ",\n"
       << "    \"frequency_penalty\": " << a.frequency_penalty << ",\n"
       << "    \"penalty_last_n\": " << a.penalty_last_n << ",\n"
       << "    \"seed\": " << a.seed << "\n"
       << "  }\n"
       << "}\n";
    return os.str();
}

static bool parse_custom_profile_json(const std::string& json_str, AdvancedSettings& a) {
    mjson::Value root;
    if (!mjson::parse(json_str, root) || !root.is_object()) return false;
    if (auto* v = root.get("model"); v && v->is_string()) a.model_path = v->str_val;
    if (auto* v = root.get("model_size_gib"); v && v->is_number()) a.model_size_gib = v->as_double(19.62);
    if (auto* v = root.get("dspark_enabled"); v && v->is_bool()) a.dspark_enabled = v->bool_val;
    if (auto* v = root.get("dspark"); v && v->is_string()) a.dspark_path = v->str_val;
    if (auto* v = root.get("dspark_block"); v && v->is_number()) a.dspark_block = static_cast<int>(v->as_int(8));
    if (auto* v = root.get("dspark_p_min"); v && v->is_number()) a.dspark_p_min = v->as_double(0.0);
    if (auto* v = root.get("dspark_p_cum"); v && v->is_number()) a.dspark_p_cum = v->as_double(0.45);
    if (auto* v = root.get("min_drafts"); v && v->is_number()) a.min_drafts = static_cast<int>(v->as_int(1));
    if (auto* v = root.get("dspark_w1_vram"); v && v->is_string()) a.dspark_w1_vram = v->str_val;
    if (auto* v = root.get("dspark_graphs"); v && v->is_bool()) a.dspark_graphs = v->bool_val;
    if (auto* v = root.get("vhead_6p2"); v && v->is_bool()) a.vhead_6p2 = v->bool_val;
    if (auto* v = root.get("dspark_fasthead"); v && v->is_number()) a.dspark_fasthead = static_cast<int>(v->as_int(0));
    if (auto* v = root.get("loop_passes"); v && v->is_number()) a.loop_passes = static_cast<int>(v->as_int(0));
    if (auto* v = root.get("suffix_spec"); v && v->is_bool()) a.suffix_spec = v->bool_val;
    if (auto* v = root.get("adaptive_blk"); v && v->is_bool()) a.adaptive_blk = v->bool_val;
    if (auto* v = root.get("prefix_cache"); v && v->is_bool()) a.prefix_cache = v->bool_val;
    if (auto* v = root.get("cuda_graphs"); v && v->is_bool()) a.cuda_graphs = v->bool_val;
    if (auto* v = root.get("phase_trace"); v && v->is_bool()) a.phase_trace = v->bool_val;
    if (auto* v = root.get("max_ctx"); v && v->is_number()) a.max_ctx = static_cast<int>(v->as_int(262144));
    if (auto* v = root.get("kv8"); v && v->is_bool()) a.kv8 = v->bool_val;
    if (auto* v = root.get("batch_lanes"); v && v->is_number()) a.batch_lanes = static_cast<int>(v->as_int(1));
    if (auto* v = root.get("pf_c"); v && v->is_number()) a.pf_c = static_cast<int>(v->as_int(128));
    if (auto* v = root.get("ncard"); v && v->is_number()) a.ncard = static_cast<int>(v->as_int(2));
    if (auto* v = root.get("card_vram_mib"); v && v->is_number()) a.card_vram_mib = static_cast<int>(v->as_int(24576));
    if (auto* v = root.get("cuda_visible_devices"); v && v->is_string()) a.gpu_mask = v->str_val;
    if (auto* v = root.get("p2p_mode"); v && v->is_string()) a.transport = v->str_val;
    if (auto* v = root.get("ring_f32"); v && v->is_bool()) a.ring_f32 = v->bool_val;
    if (auto* v = root.get("gpu_reserve_mib"); v && v->is_number()) a.gpu_reserve_mib = static_cast<int>(v->as_int(1536));
    if (auto* v = root.get("expert_ram_gib"); v && v->is_number()) a.expert_ram_gib = v->as_double(-1.0);
    if (auto* v = root.get("arena"); v && v->is_bool()) a.arena = v->bool_val;
    if (auto* v = root.get("route_profile"); v && v->is_string()) a.route_profile = v->str_val;
    if (auto* v = root.get("host"); v && v->is_string()) a.host = v->str_val;
    if (auto* v = root.get("port"); v && v->is_number()) a.port = static_cast<int>(v->as_int(8098));
    if (auto* v = root.get("max_tokens"); v && v->is_number()) a.max_tokens = static_cast<int>(v->as_int(32768));
    if (auto* v = root.get("thinking_budget_tokens"); v && v->is_number()) a.thinking_budget = static_cast<int>(v->as_int(24576));
    if (auto* v = root.get("stop_seqs"); v && v->is_string()) a.stop_seqs = v->str_val;
    if (auto* v = root.get("tool_calling"); v && v->is_bool()) a.tool_calling = v->bool_val;
    if (auto* v = root.get("structured_json"); v && v->is_bool()) a.structured_json = v->bool_val;
    if (auto* s = root.get("sampling"); s && s->is_object()) {
        if (auto* v = s->get("temperature"); v && v->is_number()) a.temperature = v->as_double(0.0);
        if (auto* v = s->get("think_temperature"); v && v->is_number()) a.think_temp = v->as_double(0.6);
        if (auto* v = s->get("answer_temperature"); v && v->is_number()) a.ans_temp = v->as_double(0.0);
        if (auto* v = s->get("dyntemp_range"); v && v->is_number()) a.dyntemp_range = v->as_double(0.0);
        if (auto* v = s->get("dyntemp_exp"); v && v->is_number()) a.dyntemp_exp = v->as_double(1.0);
        if (auto* v = s->get("think_loop_boost"); v && v->is_number()) a.think_loop_boost = v->as_double(0.25);
        if (auto* v = s->get("think_loop_window"); v && v->is_number()) a.think_loop_window = static_cast<int>(v->as_int(8192));
        if (auto* v = s->get("think_novelty_min"); v && v->is_number()) a.think_novelty_min = v->as_double(0.28);
        if (auto* v = s->get("think_novelty_grace"); v && v->is_number()) a.think_novelty_grace = static_cast<int>(v->as_int(1024));
        if (auto* v = s->get("top_p"); v && v->is_number()) a.top_p = v->as_double(0.95);
        if (auto* v = s->get("top_k"); v && v->is_number()) a.top_k = static_cast<int>(v->as_int(0));
        if (auto* v = s->get("min_p"); v && v->is_number()) a.min_p = v->as_double(0.0);
        if (auto* v = s->get("repeat_penalty"); v && v->is_number()) a.repeat_penalty = v->as_double(1.0);
        if (auto* v = s->get("presence_penalty"); v && v->is_number()) a.presence_penalty = v->as_double(0.0);
        if (auto* v = s->get("frequency_penalty"); v && v->is_number()) a.frequency_penalty = v->as_double(0.0);
        if (auto* v = s->get("penalty_last_n"); v && v->is_number()) a.penalty_last_n = static_cast<int>(v->as_int(4096));
        if (auto* v = s->get("seed"); v && v->is_number()) a.seed = v->as_int(0);
    }
    return true;
}

// -----------------------------------------------------------------------------
// Live Multi-GPU Telemetry & Pascal Driver Audit
// -----------------------------------------------------------------------------
static std::vector<GpuReading> read_gpu_readings() {
    std::vector<GpuReading> gpus;
    FILE* fp = popen(
        "nvidia-smi --query-gpu=index,name,memory.used,memory.total,temperature.gpu,power.draw,driver_version "
        "--format=csv,noheader,nounits 2>/dev/null",
        "r");
    if (!fp) return gpus;
    char buf[256];
    while (fgets(buf, sizeof(buf), fp)) {
        std::string line = trim_ws(buf);
        if (line.empty()) continue;
        std::vector<std::string> cols;
        size_t pos = 0;
        while (pos <= line.size()) {
            size_t comma = line.find(',', pos);
            if (comma == std::string::npos) {
                cols.push_back(trim_ws(line.substr(pos)));
                break;
            }
            cols.push_back(trim_ws(line.substr(pos, comma - pos)));
            pos = comma + 1;
        }
        if (cols.size() >= 6) {
            GpuReading g;
            g.index = std::atoi(cols[0].c_str());
            g.name = cols[1];
            g.used_mib = std::atoi(cols[2].c_str());
            g.total_mib = std::atoi(cols[3].c_str());
            g.temp_c = std::atoi(cols[4].c_str());
            g.watts = std::atof(cols[5].c_str());
            if (cols.size() >= 7) g.driver_ver = cols[6];
            gpus.push_back(std::move(g));
        }
    }
    pclose(fp);
    return gpus;
}

static DriverAudit classify_pascal_driver(const std::vector<GpuReading>& gpus,
                                          const std::string& driver_ver,
                                          bool is_nvdriver,
                                          const std::string& cuda_ver) {
    DriverAudit da;
    da.driver_ver = driver_ver;
    da.is_nvdriver = is_nvdriver;
    da.cuda_ver = cuda_ver;

    int major_drv = 0;
    if (!driver_ver.empty()) major_drv = std::atoi(driver_ver.c_str());

    bool has_geforce = false;
    bool has_quadro_tesla = false;
    for (const auto& g : gpus) {
        std::string up = to_lower_ascii(g.name);
        if (up.find("geforce") != std::string::npos || up.find("gtx") != std::string::npos ||
            up.find("titan") != std::string::npos) {
            has_geforce = true;
        }
        if (up.find("quadro") != std::string::npos || up.find("tesla") != std::string::npos) {
            has_quadro_tesla = true;
        }
    }
    bool multi_gpu = gpus.size() > 1;

    if (gpus.empty()) {
        da.status = "warn";
        da.badge = "NO GPU";
        da.summary = "No NVIDIA GPUs reported by nvidia-smi.";
    } else if (major_drv >= 590) {
        da.status = "error";
        da.badge = "UNSUPPORTED " + driver_ver + " (590+)";
        da.summary = "ERROR: NVIDIA 590+/R595+ WILL NOT WORK with Pascal sm_61. "
                     "Install nvdriver (multi-GPU GeForce) or Factory 580 LTS (Quadro/Tesla/1x GPU) + CUDA 12.8/12.9.";
    } else if (is_nvdriver) {
        da.status = "ok";
        da.badge = "nvdriver " + (driver_ver.empty() ? "(nvidia_rs)" : driver_ver);
        da.summary = "OK: nvdriver active — direct BAR1 P2P supported for multi-GPU GTX/Titan & Quadro Pascal.";
    } else if (multi_gpu && has_geforce) {
        da.status = "warn";
        da.badge = "FACTORY " + driver_ver + " (NEED nvdriver)";
        da.summary = "WARNING: Multi-GPU GeForce GTX/Titan MUST use nvdriver (github.com/nvdriver/nvdriver) for BAR1 P2P!";
    } else if (major_drv >= 550 && major_drv < 590 && (has_quadro_tesla || !multi_gpu)) {
        da.status = "ok";
        da.badge = "NVIDIA " + driver_ver + (has_quadro_tesla ? " LTS (Quadro)" : " LTS (1x)");
        da.summary = "OK: Factory NVIDIA 580 LTS verified for Quadro/Tesla or single-GPU Pascal.";
    } else {
        da.status = "warn";
        da.badge = "Driver " + (driver_ver.empty() ? "unknown" : driver_ver);
        da.summary = "Check driver & CUDA 12.8/12.9 (< 13.0) compatibility.";
    }

    if (!cuda_ver.empty() && std::atoi(cuda_ver.c_str()) >= 13) {
        da.status = "error";
        da.summary += " | ERROR: CUDA " + cuda_ver + " unsupported (requires CUDA 12.8/12.9 < 13.0).";
    }
    return da;
}

static DriverAudit run_live_driver_audit(const std::vector<GpuReading>& gpus) {
    bool is_nvdriver = false;
    std::string ver_line;
    {
        std::ifstream f("/proc/driver/nvidia/version");
        if (std::getline(f, ver_line)) {
            std::string lo = to_lower_ascii(ver_line);
            if (lo.find("nvdriver") != std::string::npos || lo.find("nvidia_rs") != std::string::npos) {
                is_nvdriver = true;
            }
        }
    }
    if (!is_nvdriver) {
        std::ifstream mod("/proc/modules");
        std::string line;
        while (std::getline(mod, line)) {
            if (line.rfind("nvidia_rs ", 0) == 0) {
                is_nvdriver = true;
                break;
            }
        }
    }
    std::string drv = !gpus.empty() ? gpus[0].driver_ver : "";
    std::string cuda_ver;
    std::vector<std::string> nvcc_cands;
    for (const char* env_k : {"CUDA", "CUDA_HOME", "CUDA_PATH"}) {
        if (const char* ev = std::getenv(env_k); ev && *ev) {
            nvcc_cands.push_back(std::string(ev) + "/bin/nvcc");
        }
    }
    nvcc_cands.push_back("/usr/local/cuda-12.9/bin/nvcc");
    nvcc_cands.push_back("/usr/local/cuda-12.8/bin/nvcc");
    nvcc_cands.push_back("/usr/local/cuda/bin/nvcc");
    for (const auto& cs : nvcc_cands) {
        const char* c = cs.c_str();
        if (access(c, X_OK) != 0) continue;
        std::string cmd = std::string(c) + " --version 2>/dev/null";
        FILE* fp = popen(cmd.c_str(), "r");
        if (!fp) continue;
        char buf[256];
        while (fgets(buf, sizeof(buf), fp)) {
            std::string l(buf);
            size_t p = l.find("release ");
            if (p != std::string::npos) {
                size_t comma = l.find(',', p + 8);
                cuda_ver = trim_ws(l.substr(p + 8, comma == std::string::npos ? 8 : (comma - (p + 8))));
            }
        }
        pclose(fp);
        if (!cuda_ver.empty()) break;
    }
    return classify_pascal_driver(gpus, drv, is_nvdriver, cuda_ver);
}

// -----------------------------------------------------------------------------
// Socket, Health Probe & SSE Streaming Client (Direct POSIX — Immune to Proxy)
// -----------------------------------------------------------------------------
static int connect_host_port(const std::string& host, int port, int timeout_ms) {
    struct addrinfo hints{};
    hints.ai_family = AF_UNSPEC;
    hints.ai_socktype = SOCK_STREAM;
    struct addrinfo* res = nullptr;
    std::string port_s = std::to_string(port);
    if (getaddrinfo(host.c_str(), port_s.c_str(), &hints, &res) != 0 || !res) return -1;
    int fd = -1;
    for (struct addrinfo* p = res; p != nullptr; p = p->ai_next) {
        fd = socket(p->ai_family, p->ai_socktype, p->ai_protocol);
        if (fd < 0) continue;
        struct timeval tv{timeout_ms / 1000, (timeout_ms % 1000) * 1000};
        setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
        setsockopt(fd, SOL_SOCKET, SO_SNDTIMEO, &tv, sizeof(tv));
        if (connect(fd, p->ai_addr, p->ai_addrlen) == 0) break;
        close(fd);
        fd = -1;
    }
    freeaddrinfo(res);
    return fd;
}

static bool parse_health_json(const std::string& body, HealthInfo& hi) {
    mjson::Value root;
    if (!mjson::parse(trim_ws(body), root) || !root.is_object()) return false;
    if (auto* v = root.get("ready"); v && v->is_bool()) hi.ready = v->bool_val;
    if (auto* v = root.get("loaded"); v && v->is_bool()) hi.loaded = v->bool_val;
    if (auto* v = root.get("kv8"); v && v->is_bool()) hi.kv8 = v->bool_val;
    if (auto* v = root.get("dspark_enabled"); v && v->is_bool()) hi.dspark_enabled = v->bool_val;
    if (auto* v = root.get("model"); v && v->is_string()) hi.model = v->str_val;
    if (auto* v = root.get("transport"); v && v->is_string()) hi.transport = v->str_val;
    if (auto* v = root.get("driver"); v && v->is_string()) hi.driver = v->str_val;
    if (auto* v = root.get("max_context"); v && v->is_number()) hi.max_context = v->as_int(0);
    if (auto* v = root.get("loop_passes"); v && v->is_number()) hi.loop_passes = static_cast<int>(v->as_int(3));
    if (auto* v = root.get("n_virt"); v && v->is_number()) hi.n_virt = static_cast<int>(v->as_int(48));
    if (auto* lt = root.get("last_timings"); lt && lt->is_object()) {
        if (auto* v = lt->get("predicted_per_second"); v) hi.tg_tps = v->as_double(0.0);
        if (auto* v = lt->get("prompt_per_second"); v) hi.pp_tps = v->as_double(0.0);
        if (auto* v = lt->get("dspark_acc"); v) hi.dspark_acc = v->as_double(0.0);
        if (auto* v = lt->get("dspark_tok_per_rd"); v) hi.dspark_tok_per_rd = v->as_double(0.0);
    }
    return true;
}

static HealthInfo probe_server_health(const std::string& host, int port) {
    HealthInfo hi;
    int fd = connect_host_port(host, port, 1200);
    if (fd < 0) return hi;
    std::ostringstream req;
    req << "GET /health HTTP/1.1\r\nHost: " << host << ":" << port << "\r\nConnection: close\r\n\r\n";
    std::string rstr = req.str();
    if (send(fd, rstr.data(), rstr.size(), MSG_NOSIGNAL) <= 0) {
        close(fd);
        return hi;
    }
    std::string rx;
    char buf[1024];
    for (;;) {
        ssize_t n = recv(fd, buf, sizeof(buf), 0);
        if (n <= 0) break;
        rx.append(buf, static_cast<size_t>(n));
        if (rx.size() > 32768) break;
    }
    close(fd);
    size_t hend = rx.find("\r\n\r\n");
    if (hend == std::string::npos) return hi;
    if (rx.substr(0, hend).find(" 200 ") == std::string::npos) return hi;
    parse_health_json(rx.substr(hend + 4), hi);
    return hi;
}

struct StreamResult {
    bool http_ok = false;
    std::string error_msg;
    std::string content;
    std::string reasoning;
    std::vector<std::pair<std::string, std::string>> tool_calls;
    double tg_tps = 0.0;
    double pp_tps = 0.0;
    double dspark_acc = 0.0;
    double dspark_tok_per_rd = 0.0;
    long long completion_tokens = 0;
    long long reasoning_tokens = 0;
    long long prefix_reused = 0;
    long long suffix_accepted = 0;
    long long think_loop_bursts = 0;
    bool long_loop_closed = false;
};

static bool parse_sse_line(
    const std::string& data,
    StreamResult& res,
    std::string& c_out,
    std::string& r_out
) {
    c_out.clear();
    r_out.clear();
    mjson::Value root;
    if (!mjson::parse(data, root) || !root.is_object()) return false;
    if (const auto* err = root.get("error")) {
        res.error_msg = err->get("message") ? err->get("message")->as_string("Server error") : "Server error";
        return false;
    }
    if (const auto* t = root.get("timings")) {
        if (const auto* p = t->get("prompt_per_second"); p && p->as_double() > 0.0) res.pp_tps = p->as_double();
        if (const auto* g = t->get("predicted_per_second"); g && g->as_double() > 0.0) res.tg_tps = g->as_double();
        if (const auto* a = t->get("dspark_acc"); a && a->as_double() > 0.0) res.dspark_acc = a->as_double();
        if (const auto* tr = t->get("dspark_tok_per_rd"); tr && tr->as_double() > 0.0) res.dspark_tok_per_rd = tr->as_double();
        if (const auto* pr = t->get("prefix_reused"); pr && pr->as_int() > 0) res.prefix_reused = pr->as_int();
        if (const auto* sa = t->get("suffix_accepted"); sa && sa->as_int() > 0) res.suffix_accepted = sa->as_int();
        if (const auto* lb = t->get("think_loop_bursts"); lb && lb->as_int() > 0) res.think_loop_bursts = lb->as_int();
        if (const auto* lc = t->get("long_loop_closed"); lc && lc->is_bool()) res.long_loop_closed = lc->bool_val;
    }
    if (const auto* u = root.get("usage")) {
        if (const auto* ct = u->get("completion_tokens"); ct && ct->as_int() > 0) res.completion_tokens = ct->as_int();
        if (const auto* rt = u->get("reasoning_tokens"); rt && rt->as_int() > 0) res.reasoning_tokens = rt->as_int();
    }
    const auto* ch = root.get("choices");
    if (!ch || !ch->is_array() || ch->arr_val.empty()) return true;
    const auto* d = ch->arr_val[0].get("delta");
    if (!d || !d->is_object()) return true;
    if (const auto* rc = d->get("reasoning_content"); rc && rc->is_string()) r_out = rc->str_val;
    if (const auto* c = d->get("content"); c && c->is_string()) c_out = c->str_val;
    if (const auto* tcs = d->get("tool_calls"); tcs && tcs->is_array()) {
        for (const auto& tc : tcs->arr_val) {
            const auto* fn = tc.get("function");
            if (fn && fn->is_object()) {
                std::string name = fn->get("name") ? fn->get("name")->as_string("tool") : "tool";
                std::string args = fn->get("arguments") ? fn->get("arguments")->as_string("{}") : "{}";
                res.tool_calls.emplace_back(std::move(name), std::move(args));
            }
        }
    }
    return true;
}

static StreamResult post_chat_stream(
    const GuiConfig& cfg,
    const std::string& payload,
    const std::function<void(const std::string&)>& on_rc,
    const std::function<void(const std::string&)>& on_content
) {
    StreamResult res;
    auto t0 = std::chrono::steady_clock::now();
    int sock = connect_host_port(cfg.host, cfg.port, 10000);
    if (sock < 0) {
        res.error_msg = "[Could not connect to " + cfg.host + ":" + std::to_string(cfg.port) +
                        " — select a Mode above and click ⚡ Apply to start the server]";
        return res;
    }

    std::ostringstream req;
    req << "POST /v1/chat/completions HTTP/1.1\r\n"
        << "Host: " << cfg.host << ":" << cfg.port << "\r\n"
        << "Content-Type: application/json\r\n";
    if (!cfg.api_key.empty()) req << "Authorization: Bearer " << cfg.api_key << "\r\n";
    req << "Content-Length: " << payload.size() << "\r\nConnection: close\r\n\r\n" << payload;
    std::string req_str = req.str();
    size_t sent = 0;
    while (sent < req_str.size()) {
        ssize_t w = send(sock, req_str.data() + sent, req_str.size() - sent, MSG_NOSIGNAL);
        if (w < 0 && errno == EINTR) continue;
        if (w <= 0) {
            close(sock);
            res.error_msg = "[Socket send failed]";
            return res;
        }
        sent += static_cast<size_t>(w);
    }

    std::string raw_rx, sse_buf;
    bool headers_parsed = false, chunked = false, done = false;
    size_t scan = 0;
    char buf[4096];

    auto process_sse = [&](const std::string& chunk) {
        sse_buf += chunk;
        size_t nl;
        while ((nl = sse_buf.find('\n')) != std::string::npos) {
            std::string line = sse_buf.substr(0, nl);
            sse_buf.erase(0, nl + 1);
            if (!line.empty() && line.back() == '\r') line.pop_back();
            if (line.compare(0, 6, "data: ") != 0) continue;
            std::string data = line.substr(6);
            if (data == "[DONE]") { done = true; return; }
            std::string c, r;
            if (!parse_sse_line(data, res, c, r) && !res.error_msg.empty()) {
                res.http_ok = false;
                done = true;
                return;
            }
            if (!r.empty()) { res.reasoning += r; if (on_rc) on_rc(r); }
            if (!c.empty()) { res.content += c; if (on_content) on_content(c); }
        }
    };

    while (!g_app.cancel_gen.load() && !done) {
        struct pollfd pfd{sock, POLLIN, 0};
        int pr = poll(&pfd, 1, 150);
        if (pr == 0) continue;
        if (pr < 0) { if (errno == EINTR) continue; break; }
        ssize_t n = recv(sock, buf, sizeof(buf), 0);
        if (n < 0 && errno == EINTR) continue;
        if (n <= 0) break;
        raw_rx.append(buf, static_cast<size_t>(n));

        if (!headers_parsed) {
            size_t hend = raw_rx.find("\r\n\r\n");
            if (hend == std::string::npos) continue;
            headers_parsed = true;
            std::string hdrs = raw_rx.substr(0, hend);
            if (hdrs.find(" 200 ") == std::string::npos) {
                res.error_msg = "[HTTP error: " + hdrs.substr(0, hdrs.find('\r')) + "]";
                close(sock);
                return res;
            }
            res.http_ok = true;
            chunked = (to_lower_ascii(hdrs).find("transfer-encoding: chunked") != std::string::npos);
            scan = hend + 4;
        }
        if (headers_parsed) {
            if (!chunked) {
                if (scan < raw_rx.size()) {
                    process_sse(raw_rx.substr(scan));
                    scan = raw_rx.size();
                }
            } else {
                while (scan < raw_rx.size()) {
                    size_t lend = raw_rx.find("\r\n", scan);
                    if (lend == std::string::npos) break;
                    std::string hex = raw_rx.substr(scan, lend - scan);
                    size_t semi = hex.find(';');
                    if (semi != std::string::npos) hex.resize(semi);
                    char* ep = nullptr;
                    unsigned long csz = std::strtoul(hex.c_str(), &ep, 16);
                    if (ep == hex.c_str()) break;
                    if (csz == 0) {
                        if (raw_rx.size() >= lend + 4) { done = true; scan = raw_rx.size(); }
                        break;
                    }
                    size_t dstart = lend + 2;
                    if (raw_rx.size() < dstart + csz + 2) break;
                    process_sse(raw_rx.substr(dstart, csz));
                    scan = dstart + csz + 2;
                }
            }
        }
    }
    close(sock);
    double elapsed_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    if (res.tg_tps <= 0.0 && res.completion_tokens > 0 && elapsed_s > 0.05) {
        res.tg_tps = static_cast<double>(res.completion_tokens) / elapsed_s;
    }
    return res;
}

// -----------------------------------------------------------------------------
// UI Helpers, Chat Worker & Mode Controller
// -----------------------------------------------------------------------------
static void run_ui(std::function<void()> fn) {
    auto* heap_fn = new std::function<void()>(std::move(fn));
    g_idle_add(
        +[](gpointer data) -> gboolean {
            auto* f = static_cast<std::function<void()>*>(data);
            (*f)();
            delete f;
            return 0;
        },
        heap_fn);
}

static const char* col_think() { return g_app.dark_theme ? "#CBD5E1" : "#334155"; }
static const char* col_ok()    { return g_app.dark_theme ? "#4ADE80" : "#065F2A"; }
static const char* col_info()  { return g_app.dark_theme ? "#38BDF8" : "#035388"; }
static const char* col_warn()  { return g_app.dark_theme ? "#FDE047" : "#9A3412"; }
static const char* col_err()   { return g_app.dark_theme ? "#FF7B7B" : "#B91C1C"; }

static void apply_theme_css() {
    if (!g_app.css_provider) return;
    gtk_css_provider_load_from_data(
        g_app.css_provider,
        g_app.dark_theme ? kStudioDarkCss : kStudioLightCss,
        -1, nullptr);
}

static void append_chat_markup(const std::string& markup) {
    if (!g_app.chat_buf) return;
    GtkTextIter end;
    gtk_text_buffer_get_end_iter(g_app.chat_buf, &end);
    gtk_text_buffer_insert_markup(g_app.chat_buf, &end, markup.c_str(), -1);
    gtk_text_buffer_get_end_iter(g_app.chat_buf, &end);
    gtk_text_buffer_move_mark(g_app.chat_buf, g_app.end_mark, &end);
    gtk_text_view_scroll_mark_onscreen(reinterpret_cast<GtkTextView*>(g_app.chat_view), g_app.end_mark);
}

static void append_chat_plain(const std::string& text) {
    if (!g_app.chat_buf) return;
    GtkTextIter end;
    gtk_text_buffer_get_end_iter(g_app.chat_buf, &end);
    gtk_text_buffer_insert(g_app.chat_buf, &end, text.c_str(), -1);
    gtk_text_buffer_get_end_iter(g_app.chat_buf, &end);
    gtk_text_buffer_move_mark(g_app.chat_buf, g_app.end_mark, &end);
    gtk_text_view_scroll_mark_onscreen(reinterpret_cast<GtkTextView*>(g_app.chat_view), g_app.end_mark);
}

static std::string get_buf_trimmed(GtkTextBuffer* buf) {
    if (!buf) return "";
    GtkTextIter s, e;
    gtk_text_buffer_get_start_iter(buf, &s);
    gtk_text_buffer_get_end_iter(buf, &e);
    char* raw = gtk_text_buffer_get_text(buf, &s, &e, 0);
    std::string out = raw ? raw : "";
    if (raw) g_free(raw);
    return trim_ws(out);
}

static AdvancedSettings read_adv_from_ui() {
    AdvancedSettings a = g_app.adv;
    const auto& w = g_app.adv_w;
    if (!w.model_entry) return a;
    a.model_path = trim_ws(gtk_entry_get_text(reinterpret_cast<GtkEntry*>(w.model_entry)));
    if (const char* sz = gtk_combo_box_get_active_id(reinterpret_cast<GtkComboBox*>(w.model_size_combo))) {
        a.model_size_gib = std::atof(sz);
    }
    a.dspark_enabled = gtk_toggle_button_get_active(reinterpret_cast<GtkToggleButton*>(w.dspark_check)) != 0;
    a.dspark_path = trim_ws(gtk_entry_get_text(reinterpret_cast<GtkEntry*>(w.dspark_entry)));
    a.dspark_block = gtk_spin_button_get_value_as_int(reinterpret_cast<GtkSpinButton*>(w.dblock_spin));
    a.dspark_p_min = gtk_spin_button_get_value(reinterpret_cast<GtkSpinButton*>(w.pmin_spin));
    a.dspark_p_cum = gtk_spin_button_get_value(reinterpret_cast<GtkSpinButton*>(w.pcum_spin));
    a.min_drafts = gtk_spin_button_get_value_as_int(reinterpret_cast<GtkSpinButton*>(w.mindraft_spin));
    if (const char* id = gtk_combo_box_get_active_id(reinterpret_cast<GtkComboBox*>(w.w1vram_combo))) a.dspark_w1_vram = id;
    a.dspark_graphs = gtk_toggle_button_get_active(reinterpret_cast<GtkToggleButton*>(w.dsgraphs_check)) != 0;
    a.vhead_6p2 = gtk_toggle_button_get_active(reinterpret_cast<GtkToggleButton*>(w.vhead6p2_check)) != 0;
    a.loop_passes = gtk_spin_button_get_value_as_int(reinterpret_cast<GtkSpinButton*>(w.loops_spin));
    a.suffix_spec = gtk_toggle_button_get_active(reinterpret_cast<GtkToggleButton*>(w.suffix_check)) != 0;
    a.adaptive_blk = gtk_toggle_button_get_active(reinterpret_cast<GtkToggleButton*>(w.adaptblk_check)) != 0;
    a.prefix_cache = gtk_toggle_button_get_active(reinterpret_cast<GtkToggleButton*>(w.pcache_check)) != 0;
    a.cuda_graphs = gtk_toggle_button_get_active(reinterpret_cast<GtkToggleButton*>(w.graphs_check)) != 0;
    a.phase_trace = gtk_toggle_button_get_active(reinterpret_cast<GtkToggleButton*>(w.phase_check)) != 0;

    if (const char* id = gtk_combo_box_get_active_id(reinterpret_cast<GtkComboBox*>(w.ctx_combo))) a.max_ctx = std::atoi(id);
    if (const char* id = gtk_combo_box_get_active_id(reinterpret_cast<GtkComboBox*>(w.kv_combo))) a.kv8 = (std::strcmp(id, "kv8") == 0);
    a.batch_lanes = gtk_spin_button_get_value_as_int(reinterpret_cast<GtkSpinButton*>(w.batch_spin));
    if (const char* id = gtk_combo_box_get_active_id(reinterpret_cast<GtkComboBox*>(w.pfc_combo))) a.pf_c = std::atoi(id);

    a.temperature = gtk_spin_button_get_value(reinterpret_cast<GtkSpinButton*>(w.temp_spin));
    a.think_temp = gtk_spin_button_get_value(reinterpret_cast<GtkSpinButton*>(w.ttemp_spin));
    a.ans_temp = gtk_spin_button_get_value(reinterpret_cast<GtkSpinButton*>(w.atemp_spin));
    a.dyntemp_range = gtk_spin_button_get_value(reinterpret_cast<GtkSpinButton*>(w.dynrange_spin));
    a.dyntemp_exp = gtk_spin_button_get_value(reinterpret_cast<GtkSpinButton*>(w.dynexp_spin));
    a.think_loop_boost = gtk_spin_button_get_value(reinterpret_cast<GtkSpinButton*>(w.lboost_spin));
    a.think_loop_window = gtk_spin_button_get_value_as_int(reinterpret_cast<GtkSpinButton*>(w.lwin_spin));
    a.think_novelty_min = gtk_spin_button_get_value(reinterpret_cast<GtkSpinButton*>(w.nmin_spin));
    a.think_novelty_grace = gtk_spin_button_get_value_as_int(reinterpret_cast<GtkSpinButton*>(w.ngrace_spin));
    a.top_p = gtk_spin_button_get_value(reinterpret_cast<GtkSpinButton*>(w.topp_spin));
    a.top_k = gtk_spin_button_get_value_as_int(reinterpret_cast<GtkSpinButton*>(w.topk_spin));
    a.min_p = gtk_spin_button_get_value(reinterpret_cast<GtkSpinButton*>(w.minp_spin));
    a.repeat_penalty = gtk_spin_button_get_value(reinterpret_cast<GtkSpinButton*>(w.rep_spin));
    a.presence_penalty = gtk_spin_button_get_value(reinterpret_cast<GtkSpinButton*>(w.pres_spin));
    a.frequency_penalty = gtk_spin_button_get_value(reinterpret_cast<GtkSpinButton*>(w.freq_spin));
    a.penalty_last_n = gtk_spin_button_get_value_as_int(reinterpret_cast<GtkSpinButton*>(w.lastn_spin));
    a.max_tokens = gtk_spin_button_get_value_as_int(reinterpret_cast<GtkSpinButton*>(w.maxtok_spin));
    a.thinking_budget = gtk_spin_button_get_value_as_int(reinterpret_cast<GtkSpinButton*>(w.tbudget_spin));
    a.seed = static_cast<long long>(gtk_spin_button_get_value_as_int(reinterpret_cast<GtkSpinButton*>(w.seed_spin)));
    a.stop_seqs = trim_ws(gtk_entry_get_text(reinterpret_cast<GtkEntry*>(w.stop_entry)));
    a.tool_calling = gtk_toggle_button_get_active(reinterpret_cast<GtkToggleButton*>(w.tools_check)) != 0;
    a.structured_json = gtk_toggle_button_get_active(reinterpret_cast<GtkToggleButton*>(w.json_check)) != 0;

    a.gpu_mask = trim_ws(gtk_entry_get_text(reinterpret_cast<GtkEntry*>(w.gpumask_entry)));
    if (const char* id = gtk_combo_box_get_active_id(reinterpret_cast<GtkComboBox*>(w.ncard_combo))) a.ncard = std::atoi(id);
    if (const char* id = gtk_combo_box_get_active_id(reinterpret_cast<GtkComboBox*>(w.cardvram_combo))) a.card_vram_mib = std::atoi(id);
    if (const char* id = gtk_combo_box_get_active_id(reinterpret_cast<GtkComboBox*>(w.transport_combo))) a.transport = id;
    a.ring_f32 = gtk_toggle_button_get_active(reinterpret_cast<GtkToggleButton*>(w.ringf32_check)) != 0;
    a.gpu_reserve_mib = gtk_spin_button_get_value_as_int(reinterpret_cast<GtkSpinButton*>(w.reserve_spin));
    a.expert_ram_gib = gtk_spin_button_get_value(reinterpret_cast<GtkSpinButton*>(w.expram_spin));
    a.arena = gtk_toggle_button_get_active(reinterpret_cast<GtkToggleButton*>(w.arena_check)) != 0;
    a.route_profile = trim_ws(gtk_entry_get_text(reinterpret_cast<GtkEntry*>(w.route_entry)));
    a.host = trim_ws(gtk_entry_get_text(reinterpret_cast<GtkEntry*>(w.host_entry)));
    if (a.host.empty()) a.host = "127.0.0.1";
    a.port = gtk_spin_button_get_value_as_int(reinterpret_cast<GtkSpinButton*>(w.port_spin));
    a.api_key = gtk_entry_get_text(reinterpret_cast<GtkEntry*>(w.apikey_entry));
    return a;
}

static void update_vram_fit_ui(GtkWidget* = nullptr, gpointer = nullptr) {
    if (g_app.applying_adv) return;
    if (!g_app.adv_w.vram_bar || !g_app.adv_w.vram_lbl) return;
    AdvancedSettings a = read_adv_from_ui();
    g_app.adv = a;
    VramFitResult r = compute_vram_fit(a);
    gtk_progress_bar_set_fraction(reinterpret_cast<GtkProgressBar*>(g_app.adv_w.vram_bar), r.used_pct / 100.0);
    char btxt[128];
    std::snprintf(btxt, sizeof(btxt), "%dx%dGB: ~%d / %d MiB (%.0f%%) — %s",
                  a.ncard, a.card_vram_mib / 1024, r.total_used_mib, a.card_vram_mib, r.used_pct, r.mode.c_str());
    gtk_progress_bar_set_text(reinterpret_cast<GtkProgressBar*>(g_app.adv_w.vram_bar), btxt);

    char dtxt[256];
    std::snprintf(dtxt, sizeof(dtxt),
                  "Per-Card Breakdown: Weights %d MiB | KV (%s %dK) %d MiB | DSpark %d MiB | Work %d MiB | Free %d MiB (Reserve %d MiB)",
                  r.weights_mib, a.kv8 ? "KV8" : "FP16", a.max_ctx / 1024, r.kv_mib,
                  r.dspark_mib, r.workspace_mib, r.free_after_mib, a.gpu_reserve_mib);
    gtk_label_set_text(reinterpret_cast<GtkLabel*>(g_app.adv_w.vram_lbl), dtxt);
}

static void stream_chat_worker(std::string prompt, int effort_idx, bool show_think, AdvancedSettings snap) {
    std::string sys_prompt = load_system_prompt();
    std::string model_name;
    std::string msgs_json = std::string("{\"role\":\"system\",\"content\":\"") +
                            mjson::escape_string(sys_prompt) + "\"}";
    {
        std::lock_guard<std::mutex> lk(g_app.mu);
        model_name = (g_app.cfg.model != "auto" && !g_app.cfg.model.empty())
                         ? g_app.cfg.model
                         : (!g_app.detected_model.empty() ? g_app.detected_model : "inkling-2-mini-pascal");
        g_app.history.push_back({"user", prompt});
        if (g_app.history.size() > g_app.history_window_start &&
            (g_app.history.size() - g_app.history_window_start) > 20) {
            g_app.history_window_start = g_app.history.size() - 10;
        }
        for (size_t i = g_app.history_window_start; i < g_app.history.size(); ++i) {
            msgs_json += ",{\"role\":\"" + g_app.history[i].role +
                         "\",\"content\":\"" + mjson::escape_string(g_app.history[i].content) + "\"}";
        }
    }

    int ei = (effort_idx >= 0 && effort_idx < kNumEfforts) ? effort_idx : 4;
    std::ostringstream body;
    body << "{\"model\":\"" << mjson::escape_string(model_name) << "\",\"stream\":true,"
         << "\"reasoning_effort\":\"" << kEfforts[ei].key << "\","
         << "\"max_tokens\":" << snap.max_tokens << ","
         << "\"thinking_budget_tokens\":" << snap.thinking_budget << ","
         << "\"temperature\":" << snap.temperature << ","
         << "\"think_temperature\":" << snap.think_temp << ","
         << "\"answer_temperature\":" << snap.ans_temp << ","
         << "\"dyntemp_range\":" << snap.dyntemp_range << ","
         << "\"dyntemp_exp\":" << snap.dyntemp_exp << ","
         << "\"think_loop_boost\":" << snap.think_loop_boost << ","
         << "\"think_loop_window\":" << snap.think_loop_window << ","
         << "\"think_novelty_min\":" << snap.think_novelty_min << ","
         << "\"think_novelty_grace\":" << snap.think_novelty_grace << ","
         << "\"suffix_spec\":" << (snap.suffix_spec ? "true" : "false") << ","
         << "\"adaptive_blk\":" << (snap.adaptive_blk ? "true" : "false") << ","
         << "\"prefix_cache\":" << (snap.prefix_cache ? "true" : "false") << ","
         << "\"top_p\":" << snap.top_p << ","
         << "\"top_k\":" << snap.top_k << ","
         << "\"min_p\":" << snap.min_p << ","
         << "\"repeat_penalty\":" << snap.repeat_penalty << ","
         << "\"presence_penalty\":" << snap.presence_penalty << ","
         << "\"frequency_penalty\":" << snap.frequency_penalty << ","
         << "\"penalty_last_n\":" << snap.penalty_last_n << ","
         << "\"seed\":" << snap.seed << ",";
    if (!snap.stop_seqs.empty()) {
        body << "\"stop\":[";
        size_t pos = 0;
        bool first = true;
        while (pos <= snap.stop_seqs.size()) {
            size_t c = snap.stop_seqs.find(',', pos);
            std::string tok = trim_ws(c == std::string::npos ? snap.stop_seqs.substr(pos)
                                                             : snap.stop_seqs.substr(pos, c - pos));
            if (!tok.empty()) {
                if (!first) body << ",";
                body << "\"" << mjson::escape_string(tok) << "\"";
                first = false;
            }
            if (c == std::string::npos) break;
            pos = c + 1;
        }
        body << "],";
    }
    if (snap.structured_json) {
        body << "\"response_format\":{\"type\":\"json_object\"},";
    }
    body << "\"messages\":[" << msgs_json << "]}";

    run_ui([]() { append_chat_markup("<b>Inkling-2:</b> "); });

    bool in_think = false;
    size_t silent_chars = 0;
    bool silent_emitted = false;

    auto on_rc = [&](const std::string& rc) {
        if (!show_think) {
            silent_chars += rc.size();
            return;
        }
        bool first = !in_think;
        in_think = true;
        run_ui([rc, first]() {
            if (first) append_chat_markup(std::string("\n<span foreground=\"") + col_think() + "\" size=\"small\"><i>[Thinking] </i></span>");
            char* esc = g_markup_escape_text(rc.c_str(), -1);
            append_chat_markup(std::string("<span foreground=\"") + col_think() + "\" size=\"small\"><i>" + esc + "</i></span>");
            g_free(esc);
        });
    };

    auto on_content = [&](const std::string& c) {
        bool close_th = in_think;
        in_think = false;
        size_t sc = 0;
        if (!show_think && silent_chars > 0 && !silent_emitted) {
            sc = silent_chars;
            silent_emitted = true;
        }
        run_ui([c, close_th, sc]() {
            if (close_th) {
                append_chat_markup(std::string("<span foreground=\"") + col_think() + "\" size=\"small\"><i> [/Thinking]</i></span>\n");
            } else if (sc > 0) {
                append_chat_markup(std::string("<span foreground=\"") + col_think() + "\" size=\"small\"><i>[🧠 Reasoned silently: " +
                                   std::to_string(sc) + " chars]</i></span>\n");
            }
            append_chat_plain(c);
        });
    };

    GuiConfig req_cfg = g_app.cfg;
    req_cfg.host = snap.host;
    req_cfg.port = snap.port;
    if (!snap.api_key.empty()) req_cfg.api_key = snap.api_key;
    StreamResult res = post_chat_stream(req_cfg, body.str(), on_rc, on_content);

    if (in_think) {
        run_ui([]() {
            append_chat_markup(std::string("<span foreground=\"") + col_think() + "\" size=\"small\"><i> [/Thinking]</i></span>\n");
        });
    }

    if (!res.http_ok) {
        {
            std::lock_guard<std::mutex> lk(g_app.mu);
            if (!g_app.history.empty() && g_app.history.back().role == "user" &&
                g_app.history.back().content == prompt) {
                g_app.history.pop_back();
            }
        }
        std::string err = res.error_msg.empty() ? "[Inference request failed]" : res.error_msg;
        run_ui([err]() {
            char* esc = g_markup_escape_text(err.c_str(), -1);
            append_chat_markup(std::string("\n<span foreground=\"") + col_err() + "\"><b>" + esc + "</b></span>\n\n");
            g_free(esc);
            gtk_widget_set_sensitive(g_app.send_btn, 1);
            gtk_widget_set_sensitive(g_app.stop_btn, 0);
            g_app.generating.store(false);
        });
        return;
    }

    append_history_jsonl("user", prompt);
    if (!res.content.empty()) {
        append_history_jsonl("assistant", res.content);
        std::lock_guard<std::mutex> lk(g_app.mu);
        g_app.history.push_back({"assistant", res.content});
        g_app.last_reply = res.content;
        if (res.tg_tps > 0.0) {
            char sbuf[128];
            std::snprintf(sbuf, sizeof(sbuf), "⚡ %.1f tok/s · PP %.0f", res.tg_tps, res.pp_tps);
            g_app.last_speed_str = sbuf;
            g_app.last_dspark_acc = res.dspark_acc;
            g_app.last_dspark_tprd = res.dspark_tok_per_rd;
        }
    }

    run_ui([res]() {
        for (const auto& tc : res.tool_calls) {
            std::string raw = "[🔧 Tool Call: " + tc.first + "(" + tc.second + ")]";
            char* esc = g_markup_escape_text(raw.c_str(), -1);
            append_chat_markup(std::string("\n<span foreground=\"") + col_info() + "\" size=\"small\"><b>" + esc + "</b></span>");
            g_free(esc);
        }
        if (res.tg_tps > 0.0) {
            std::ostringstream f;
            f << std::fixed;
            f << "\n<span foreground=\"" << col_ok() << "\" size=\"small\"><b>[⚡ Decode: "
              << std::setprecision(1) << res.tg_tps << " tok/s | PP: "
              << std::setprecision(0) << res.pp_tps << " tok/s";
            if (res.dspark_acc > 0.0) {
                f << " | DSpark: " << std::setprecision(0) << (res.dspark_acc * 100.0)
                  << "% (" << std::setprecision(1) << res.dspark_tok_per_rd << " t/rd)";
            }
            if (res.prefix_reused > 0) f << " | Prefix: +" << res.prefix_reused;
            if (res.suffix_accepted > 0) f << " | Suffix: +" << res.suffix_accepted;
            if (res.think_loop_bursts > 0) {
                f << " | LoopBursts: " << res.think_loop_bursts << (res.long_loop_closed ? " (closed)" : "");
            }
            f << " | Think: " << res.reasoning_tokens << " tok]</b></span>\n\n";
            append_chat_markup(f.str());
        } else {
            append_chat_plain("\n\n");
        }
        gtk_widget_set_sensitive(g_app.send_btn, 1);
        gtk_widget_set_sensitive(g_app.stop_btn, 0);
        g_app.generating.store(false);
    });
}

// -----------------------------------------------------------------------------
// Live Agent Bus Sidecar & Pop-Out Viewer (O(1) stat() Cached)
// -----------------------------------------------------------------------------
static std::string resolve_bus_path(const GuiConfig& cfg) {
    if (!cfg.bus_file.empty()) return cfg.bus_file;
    if (const char* env_p = std::getenv("SFNX_AGENT_BUS_PATH"); env_p && env_p[0] != '\0') return env_p;
    if (const char* xdg = std::getenv("XDG_DATA_HOME"); xdg && xdg[0] != '\0') {
        return std::string(xdg) + "/z420_agent_bus/bus.jsonl";
    }
    const char* home = std::getenv("HOME");
    std::string base = (home && home[0] != '\0') ? std::string(home) : "/tmp";
    return base + "/.local/share/z420_agent_bus/bus.jsonl";
}

static bool parse_bus_line(const std::string& line, BusEnvelope& out) {
    std::string trimmed = trim_ws(line);
    if (trimmed.empty()) return false;
    mjson::Value root;
    if (!mjson::parse(trimmed, root) || !root.is_object()) return false;
    out = BusEnvelope{};
    if (auto* v = root.get("seq")) out.seq = v->as_int(0);
    if (auto* v = root.get("ts")) out.ts = v->as_string();
    if (auto* v = root.get("from")) out.from = v->as_string();
    if (auto* v = root.get("to")) out.to = v->as_string();
    if (auto* v = root.get("kind")) out.kind = v->as_string("chat");
    if (auto* v = root.get("thread_id")) out.thread_id = v->as_string();
    if (auto* v = root.get("body")) out.body = v->as_string();
    return !out.from.empty() || !out.body.empty();
}

static std::string parent_dir_of(const std::string& path) {
    size_t pos = path.rfind('/');
    return (pos == std::string::npos || pos == 0) ? "." : path.substr(0, pos);
}

static bool refresh_bus_cache(bool force) {
    const std::string path = resolve_bus_path(g_app.cfg);
    struct stat st{};
    if (stat(path.c_str(), &st) != 0) {
        std::lock_guard<std::mutex> lk(g_app.mu);
        if (!force && g_app.bus_ever_loaded && g_app.bus_msgs.empty()) return false;
        g_app.bus_msgs.clear();
        g_app.bus_last_mtime = 0;
        g_app.bus_last_size = -1;
        g_app.bus_ever_loaded = true;
        return true;
    }
    {
        std::lock_guard<std::mutex> lk(g_app.mu);
        if (!force && g_app.bus_ever_loaded && st.st_mtime == g_app.bus_last_mtime && st.st_size == g_app.bus_last_size) {
            return false;
        }
    }
    std::ifstream in(path);
    std::vector<BusEnvelope> parsed;
    std::string line;
    while (std::getline(in, line)) {
        BusEnvelope env;
        if (parse_bus_line(line, env)) parsed.push_back(std::move(env));
    }
    if (parsed.size() > 80) parsed.erase(parsed.begin(), parsed.end() - 80);
    std::lock_guard<std::mutex> lk(g_app.mu);
    g_app.bus_msgs = std::move(parsed);
    g_app.bus_last_mtime = st.st_mtime;
    g_app.bus_last_size = st.st_size;
    g_app.bus_ever_loaded = true;
    return true;
}

static bool append_bus_envelope(const std::string& path, const std::string& from,
                                const std::string& to, const std::string& body) {
    ensure_dir_recursive(parent_dir_of(path));
    int fd = open((path + ".lock").c_str(), O_CREAT | O_RDWR, 0644);
    if (fd < 0) return false;
    flock(fd, LOCK_EX);
    long long next_seq = 1;
    {
        std::ifstream ci(path);
        std::string l;
        while (std::getline(ci, l)) if (!trim_ws(l).empty()) ++next_seq;
    }
    auto now = std::chrono::system_clock::now();
    long long epoch_ms = std::chrono::duration_cast<std::chrono::milliseconds>(now.time_since_epoch()).count();
    std::time_t now_t = std::chrono::system_clock::to_time_t(now);
    struct tm tm_now{};
    localtime_r(&now_t, &tm_now);
    char ts_buf[32];
    std::strftime(ts_buf, sizeof(ts_buf), "%Y-%m-%d %H:%M:%S", &tm_now);
    std::ofstream out(path, std::ios::app);
    bool ok = false;
    if (out.good()) {
        out << "{\"seq\":" << next_seq << ",\"ts\":\"" << ts_buf << "\",\"epoch_ms\":" << epoch_ms
            << ",\"from\":\"" << mjson::escape_string(from) << "\",\"to\":\"" << mjson::escape_string(to)
            << "\",\"kind\":\"chat\",\"thread_id\":\"inkling-studio\",\"body\":\""
            << mjson::escape_string(body) << "\"}\n";
        out.flush();
        ok = out.good();
    }
    flock(fd, LOCK_UN);
    close(fd);
    return ok;
}

static void render_bus_into(BusPaneWidgets& w) {
    if (!w.text_buf || !w.text_view) return;
    std::vector<BusEnvelope> msgs;
    {
        std::lock_guard<std::mutex> lk(g_app.mu);
        msgs = g_app.bus_msgs;
    }
    int fidx = w.filter_combo ? gtk_combo_box_get_active(reinterpret_cast<GtkComboBox*>(w.filter_combo)) : 0;
    std::vector<BusEnvelope> shown;
    for (const auto& m : msgs) {
        if (fidx == 1) {
            std::string f = to_lower_ascii(m.from), t = to_lower_ascii(m.to);
            if (f.find("inkling") == std::string::npos && t.find("inkling") == std::string::npos &&
                f != "antigravity" && t != "antigravity") continue;
        }
        shown.push_back(m);
    }
    if (fidx == 2 && shown.size() > 15) shown.erase(shown.begin(), shown.end() - 15);
    if (w.header_label) {
        std::string h = "📡 Agent Bus: " + std::to_string(shown.size()) + "/" + std::to_string(msgs.size());
        gtk_label_set_text(reinterpret_cast<GtkLabel*>(w.header_label), h.c_str());
    }
    gtk_text_buffer_set_text(w.text_buf, "", 0);
    GtkTextIter end;
    std::string markup;
    for (const auto& m : shown) {
        char* ef = g_markup_escape_text(m.from.c_str(), -1);
        char* et = g_markup_escape_text(m.to.c_str(), -1);
        char* ets = g_markup_escape_text(m.ts.c_str(), -1);
        char* eb = g_markup_escape_text(m.body.substr(0, 1800).c_str(), -1);
        markup += "<b>[#" + std::to_string(m.seq) + " " + (ef ? ef : "") + " → " + (et ? et : "") +
                  "]</b> <span foreground=\"" + std::string(col_think()) + "\" size=\"small\">" + (ets ? ets : "") + "</span>\n" +
                  (eb ? eb : "") + "\n────────────────────────\n";
        if (ef) g_free(ef);
        if (et) g_free(et);
        if (ets) g_free(ets);
        if (eb) g_free(eb);
    }
    if (markup.empty()) markup = "<i>No Agent Bus messages yet.</i>";
    gtk_text_buffer_get_end_iter(w.text_buf, &end);
    gtk_text_buffer_insert_markup(w.text_buf, &end, markup.c_str(), -1);
    gtk_text_buffer_get_end_iter(w.text_buf, &end);
    gtk_text_buffer_move_mark(w.text_buf, w.end_mark, &end);
    gtk_text_view_scroll_mark_onscreen(reinterpret_cast<GtkTextView*>(w.text_view), w.end_mark);
}

static void render_visible_bus_viewers() {
    if (g_app.sidecar_visible && g_app.sidecar.root_box) render_bus_into(g_app.sidecar);
    if (g_app.popout_win && gtk_widget_get_visible(g_app.popout_win)) render_bus_into(g_app.popout);
}

static void on_bus_refresh(GtkWidget*, gpointer) { refresh_bus_cache(true); render_visible_bus_viewers(); }
static void on_bus_filter(GtkWidget*, gpointer)  { render_visible_bus_viewers(); }
static void on_bus_post(GtkWidget*, gpointer ud) {
    auto* w = static_cast<BusPaneWidgets*>(ud);
    if (!w || !w->post_entry) return;
    std::string msg = trim_ws(gtk_entry_get_text(reinterpret_cast<GtkEntry*>(w->post_entry)));
    if (msg.empty()) return;
    if (append_bus_envelope(resolve_bus_path(g_app.cfg), "inkling-studio", "antigravity", msg)) {
        gtk_entry_set_text(reinterpret_cast<GtkEntry*>(w->post_entry), "");
        refresh_bus_cache(true);
        render_visible_bus_viewers();
    }
}

static void on_popout_clicked(GtkWidget*, gpointer);

static void on_toggle_sidecar(GtkWidget*, gpointer) {
    if (!g_app.sidecar.root_box || !g_app.window) return;
    if (!g_app.sidecar_visible) {
        gtk_window_get_size(reinterpret_cast<GtkWindow*>(g_app.window), &g_app.saved_compact_w, &g_app.saved_compact_h);
        g_app.sidecar_visible = true;
        gtk_widget_show(g_app.sidecar.root_box);
        if (g_app.saved_compact_w < 1200) {
            gtk_window_resize(reinterpret_cast<GtkWindow*>(g_app.window), 1260, std::max(720, g_app.saved_compact_h));
        }
        gtk_paned_set_position(reinterpret_cast<GtkPaned*>(g_app.main_paned), 820);
        gtk_button_set_label(reinterpret_cast<GtkButton*>(g_app.sidecar_btn), "📡 Hide Bus");
        refresh_bus_cache(true);
        render_bus_into(g_app.sidecar);
    } else {
        g_app.sidecar_visible = false;
        gtk_widget_hide(g_app.sidecar.root_box);
        gtk_window_resize(reinterpret_cast<GtkWindow*>(g_app.window), g_app.saved_compact_w, g_app.saved_compact_h);
        gtk_button_set_label(reinterpret_cast<GtkButton*>(g_app.sidecar_btn), "📡 Sidecar");
    }
}

static void on_dock_popout(GtkWidget*, gpointer) {
    if (g_app.popout_win) gtk_widget_hide(g_app.popout_win);
    if (!g_app.sidecar_visible) on_toggle_sidecar(nullptr, nullptr);
}

static gboolean on_popout_delete(GtkWidget* win, void*, gpointer) { gtk_widget_hide(win); return 1; }

static GtkWidget* build_bus_box(BusPaneWidgets& w, bool is_popout) {
    w.root_box = gtk_box_new(GTK_ORIENTATION_VERTICAL, 4);
    gtk_container_set_border_width(reinterpret_cast<GtkContainer*>(w.root_box), 6);
    gtk_widget_set_size_request(w.root_box, 380, -1);

    GtkWidget* hdr = gtk_box_new(GTK_ORIENTATION_HORIZONTAL, 4);
    gtk_style_context_add_class(gtk_widget_get_style_context(hdr), "mode-strip");
    w.header_label = gtk_label_new("📡 Agent Bus");
    gtk_label_set_xalign(reinterpret_cast<GtkLabel*>(w.header_label), 0.0f);
    w.filter_combo = gtk_combo_box_text_new();
    gtk_combo_box_text_append(reinterpret_cast<GtkComboBoxText*>(w.filter_combo), "all", "All");
    gtk_combo_box_text_append(reinterpret_cast<GtkComboBoxText*>(w.filter_combo), "2w", "Inkling/AGY");
    gtk_combo_box_text_append(reinterpret_cast<GtkComboBoxText*>(w.filter_combo), "15", "Latest 15");
    gtk_combo_box_set_active(reinterpret_cast<GtkComboBox*>(w.filter_combo), 0);
    g_signal_connect_data(w.filter_combo, "changed", reinterpret_cast<void*>(on_bus_filter), nullptr, nullptr, 0);

    GtkWidget* ref = gtk_button_new_with_label("🔄");
    g_signal_connect_data(ref, "clicked", reinterpret_cast<void*>(on_bus_refresh), nullptr, nullptr, 0);
    GtkWidget* mb = gtk_button_new_with_label(is_popout ? "⬅ Dock" : "🪟 Pop Out");
    g_signal_connect_data(mb, "clicked", reinterpret_cast<void*>(is_popout ? on_dock_popout : on_popout_clicked), nullptr, nullptr, 0);

    gtk_box_pack_start(reinterpret_cast<GtkBox*>(hdr), w.header_label, 1, 1, 0);
    gtk_box_pack_start(reinterpret_cast<GtkBox*>(hdr), w.filter_combo, 0, 0, 0);
    gtk_box_pack_start(reinterpret_cast<GtkBox*>(hdr), ref, 0, 0, 0);
    gtk_box_pack_start(reinterpret_cast<GtkBox*>(hdr), mb, 0, 0, 0);
    gtk_box_pack_start(reinterpret_cast<GtkBox*>(w.root_box), hdr, 0, 1, 0);

    GtkWidget* sc = gtk_scrolled_window_new(nullptr, nullptr);
    gtk_scrolled_window_set_policy(reinterpret_cast<GtkScrolledWindow*>(sc), GTK_POLICY_NEVER, GTK_POLICY_AUTOMATIC);
    w.text_view = gtk_text_view_new();
    gtk_text_view_set_editable(reinterpret_cast<GtkTextView*>(w.text_view), 0);
    gtk_text_view_set_cursor_visible(reinterpret_cast<GtkTextView*>(w.text_view), 0);
    gtk_text_view_set_wrap_mode(reinterpret_cast<GtkTextView*>(w.text_view), GTK_WRAP_WORD_CHAR);
    gtk_style_context_add_class(gtk_widget_get_style_context(w.text_view), "mono-view");
    w.text_buf = gtk_text_view_get_buffer(reinterpret_cast<GtkTextView*>(w.text_view));
    GtkTextIter eit;
    gtk_text_buffer_get_end_iter(w.text_buf, &eit);
    w.end_mark = gtk_text_buffer_create_mark(w.text_buf, "bus_end", &eit, 0);
    gtk_container_add(reinterpret_cast<GtkContainer*>(sc), w.text_view);
    gtk_box_pack_start(reinterpret_cast<GtkBox*>(w.root_box), sc, 1, 1, 0);

    GtkWidget* prow = gtk_box_new(GTK_ORIENTATION_HORIZONTAL, 4);
    w.post_entry = gtk_entry_new();
    gtk_entry_set_placeholder_text(reinterpret_cast<GtkEntry*>(w.post_entry), "Post to Agent Bus...");
    g_signal_connect_data(w.post_entry, "activate", reinterpret_cast<void*>(on_bus_post), &w, nullptr, 0);
    GtkWidget* pbtn = gtk_button_new_with_label("📨 Post");
    g_signal_connect_data(pbtn, "clicked", reinterpret_cast<void*>(on_bus_post), &w, nullptr, 0);
    gtk_box_pack_start(reinterpret_cast<GtkBox*>(prow), w.post_entry, 1, 1, 0);
    gtk_box_pack_start(reinterpret_cast<GtkBox*>(prow), pbtn, 0, 0, 0);
    gtk_box_pack_start(reinterpret_cast<GtkBox*>(w.root_box), prow, 0, 1, 0);
    return w.root_box;
}

static void on_popout_clicked(GtkWidget*, gpointer) {
    if (!g_app.popout_win) {
        g_app.popout_win = gtk_window_new(GTK_WINDOW_TOPLEVEL);
        gtk_window_set_title(reinterpret_cast<GtkWindow*>(g_app.popout_win), "📡 Agent Bus — Inkling 2 Pascal Studio");
        gtk_window_set_default_size(reinterpret_cast<GtkWindow*>(g_app.popout_win), 620, 680);
        gtk_style_context_add_class(gtk_widget_get_style_context(g_app.popout_win),
                                    g_app.dark_theme ? "studio-dark" : "studio-light");
        g_signal_connect_data(g_app.popout_win, "delete-event", reinterpret_cast<void*>(on_popout_delete), nullptr, nullptr, 0);
        gtk_container_add(reinterpret_cast<GtkContainer*>(g_app.popout_win), build_bus_box(g_app.popout, true));
    }
    gtk_widget_show_all(g_app.popout_win);
    gtk_window_present(reinterpret_cast<GtkWindow*>(g_app.popout_win));
    refresh_bus_cache(true);
    render_bus_into(g_app.popout);
}

static gboolean on_bus_tick(gpointer) {
    bool need = (g_app.sidecar_visible && g_app.sidecar.root_box) ||
                (g_app.popout_win && gtk_widget_get_visible(g_app.popout_win));
    if (need && refresh_bus_cache(false)) render_visible_bus_viewers();
    return 1;
}

// -----------------------------------------------------------------------------
// Server Control (serve/inkling_ctl.sh) & File Picker Callbacks
// -----------------------------------------------------------------------------
static std::string resolve_ctl_script(const GuiConfig& cfg) {
    if (!cfg.ctl_script.empty()) return (access(cfg.ctl_script.c_str(), X_OK) == 0) ? cfg.ctl_script : "";
    if (access("./serve/inkling_ctl.sh", X_OK) == 0) return "./serve/inkling_ctl.sh";
    if (access("../serve/inkling_ctl.sh", X_OK) == 0) return "../serve/inkling_ctl.sh";
    char exe_buf[PATH_MAX];
    ssize_t elen = readlink("/proc/self/exe", exe_buf, sizeof(exe_buf) - 1);
    if (elen > 0) {
        exe_buf[elen] = '\0';
        std::string dir(exe_buf);
        size_t sl = dir.rfind('/');
        if (sl != std::string::npos) {
            std::string parent = dir.substr(0, sl);
            size_t sl2 = parent.rfind('/');
            if (sl2 != std::string::npos) {
                std::string cand = parent.substr(0, sl2) + "/serve/inkling_ctl.sh";
                if (access(cand.c_str(), X_OK) == 0) return cand;
            }
        }
    }
    return "";
}

static int run_ctl_command(const std::string& ctl, const std::vector<std::string>& args) {
    pid_t pid = fork();
    if (pid < 0) return -1;
    if (pid == 0) {
        int devnull = open("/dev/null", O_RDWR);
        if (devnull >= 0) {
            dup2(devnull, STDIN_FILENO);
            dup2(devnull, STDOUT_FILENO);
            dup2(devnull, STDERR_FILENO);
            if (devnull > STDERR_FILENO) close(devnull);
        }
        std::vector<char*> argv;
        argv.push_back(const_cast<char*>(ctl.c_str()));
        for (const auto& a : args) argv.push_back(const_cast<char*>(a.c_str()));
        argv.push_back(nullptr);
        execv(ctl.c_str(), argv.data());
        _exit(127);
    }
    int status = 0;
    while (waitpid(pid, &status, 0) < 0) if (errno != EINTR) return -1;
    return WIFEXITED(status) ? WEXITSTATUS(status) : -1;
}

static void launch_ctl_async(const std::vector<std::string>& args, const std::string& desc, bool wait_ready) {
    if (g_app.switching.load() || g_app.resolved_ctl.empty()) return;
    g_app.switching.store(true);
    gtk_widget_set_sensitive(g_app.apply_mode_btn, 0);
    gtk_widget_set_sensitive(g_app.stop_srv_btn, 0);
    append_chat_markup(std::string("<span foreground=\"") + col_info() + "\"><i>[⏳ " + desc + "...]</i></span>\n");
    std::string ctl = g_app.resolved_ctl;
    std::string host = g_app.cfg.host;
    int port = g_app.cfg.port;
    std::thread([ctl, args, host, port, wait_ready]() {
        std::vector<std::string> full = {"--host", host, "--port", std::to_string(port)};
        full.insert(full.end(), args.begin(), args.end());
        int rc = run_ctl_command(ctl, full);
        if (rc != 0) {
            run_ui([rc]() {
                append_chat_markup(std::string("<span foreground=\"") + col_err() + "\"><b>[❌ Server control exited code " + std::to_string(rc) + "]</b></span>\n\n");
            });
        } else if (!wait_ready) {
            run_ui([]() {
                append_chat_markup(std::string("<span foreground=\"") + col_ok() + "\"><b>[⏹ Inkling-2 server stopped — VRAM freed.]</b></span>\n\n");
            });
        } else {
            HealthInfo ok_hi;
            std::string dead_err;
            std::string pid_file = "/tmp/sfnx-inkling-" + std::to_string(port) + ".pid";
            std::string log_file = "/tmp/sfnx-inkling-" + std::to_string(port) + ".log";
            for (int i = 0; i < 60; ++i) {
                std::this_thread::sleep_for(std::chrono::seconds(1));
                HealthInfo hi = probe_server_health(host, port);
                if (hi.ready && hi.loaded) { ok_hi = hi; break; }
                if (i >= 2) {
                    std::ifstream pf(pid_file);
                    long srv_pid = 0;
                    if (pf >> srv_pid && srv_pid > 1 && kill(static_cast<pid_t>(srv_pid), 0) != 0) {
                        std::ifstream lf(log_file);
                        std::string ln, last_nonempty, err_ln;
                        while (std::getline(lf, ln)) {
                            std::string t = trim_ws(ln);
                            if (!t.empty()) last_nonempty = t;
                            if (t.find("RuntimeError:") != std::string::npos ||
                                t.find("out of memory") != std::string::npos ||
                                t.find("ERROR") != std::string::npos) {
                                err_ln = t;
                            }
                        }
                        dead_err = !err_ln.empty() ? err_ln : (!last_nonempty.empty() ? last_nonempty : "Server process exited early");
                        break;
                    }
                }
            }
            run_ui([ok_hi, dead_err, log_file]() {
                if (ok_hi.ready) {
                    append_chat_markup(std::string("<span foreground=\"") + col_ok() + "\"><b>[✅ Server Ready: " + ok_hi.model +
                                       " (" + std::to_string(ok_hi.max_context / 1024) + "K)]</b></span>\n\n");
                } else if (!dead_err.empty()) {
                    char* esc = g_markup_escape_text(dead_err.c_str(), -1);
                    append_chat_markup(std::string("<span foreground=\"") + col_err() + "\"><b>[❌ Server exited: " +
                                       (esc ? esc : "") + "]</b></span>\n<span foreground=\"" + col_think() +
                                       "\" size=\"small\">Log: " + log_file + "</span>\n\n");
                    if (esc) g_free(esc);
                } else {
                    append_chat_markup(std::string("<span foreground=\"") + col_warn() + "\"><b>[⚠️ Server started; still loading or check " + log_file + "]</b></span>\n\n");
                }
            });
        }
        run_ui([]() {
            gtk_widget_set_sensitive(g_app.apply_mode_btn, 1);
            gtk_widget_set_sensitive(g_app.stop_srv_btn, 1);
            g_app.switching.store(false);
        });
    }).detach();
}

static void on_apply_mode(GtkWidget*, gpointer) {
    int idx = gtk_combo_box_get_active(reinterpret_cast<GtkComboBox*>(g_app.mode_combo));
    if (idx < 0 || idx >= kNumPresets) return;
    launch_ctl_async({"--switch", kPresets[idx].id}, std::string("Switching preset to ") + kPresets[idx].id, true);
}

static void on_stop_server(GtkWidget*, gpointer) {
    launch_ctl_async({"--stop"}, "Stopping Inkling-2 server", false);
}

static void on_browse_file(GtkWidget*, gpointer entry_ptr) {
    auto* entry = static_cast<GtkWidget*>(entry_ptr);
    GtkWidget* dlg = gtk_file_chooser_dialog_new(
        "Select File", reinterpret_cast<GtkWindow*>(g_app.window), GTK_FILE_CHOOSER_ACTION_OPEN,
        "_Cancel", GTK_RESPONSE_CANCEL, "_Open", GTK_RESPONSE_ACCEPT, nullptr);
    if (gtk_dialog_run(reinterpret_cast<GtkDialog*>(dlg)) == GTK_RESPONSE_ACCEPT) {
        char* fn = gtk_file_chooser_get_filename(reinterpret_cast<GtkFileChooser*>(dlg));
        if (fn) {
            gtk_entry_set_text(reinterpret_cast<GtkEntry*>(entry), fn);
            g_free(fn);
            update_vram_fit_ui();
        }
    }
    gtk_widget_destroy(dlg);
}

static void on_save_custom_profile(GtkWidget*, gpointer) {
    AdvancedSettings a = read_adv_from_ui();
    g_app.adv = a;
    g_app.cfg.host = a.host;
    g_app.cfg.port = a.port;
    g_app.cfg.api_key = a.api_key;
    ensure_dir_recursive(xdg_data_dir());
    std::string js = serialize_custom_profile_json(a);
    std::ofstream out(custom_profile_path(), std::ios::trunc);
    out << js;
    append_chat_markup(std::string("<span foreground=\"") + col_ok() + "\"><b>[💾 Saved custom profile to " +
                       custom_profile_path() + "]</b></span>\n\n");
}

static void on_apply_custom_profile(GtkWidget*, gpointer) {
    on_save_custom_profile(nullptr, nullptr);
    launch_ctl_async({"--apply-custom", custom_profile_path()}, "Applying Custom Profile & Restarting Server", true);
}

static void apply_adv_to_ui(AdvancedSettings a) {
    const auto& w = g_app.adv_w;
    if (!w.model_entry) return;
    g_app.applying_adv = true;
    gtk_entry_set_text(reinterpret_cast<GtkEntry*>(w.model_entry), a.model_path.c_str());
    gtk_toggle_button_set_active(reinterpret_cast<GtkToggleButton*>(w.dspark_check), a.dspark_enabled ? 1 : 0);
    gtk_entry_set_text(reinterpret_cast<GtkEntry*>(w.dspark_entry), a.dspark_path.c_str());
    gtk_spin_button_set_value(reinterpret_cast<GtkSpinButton*>(w.dblock_spin), a.dspark_block);
    gtk_spin_button_set_value(reinterpret_cast<GtkSpinButton*>(w.pmin_spin), a.dspark_p_min);
    gtk_spin_button_set_value(reinterpret_cast<GtkSpinButton*>(w.pcum_spin), a.dspark_p_cum);
    gtk_spin_button_set_value(reinterpret_cast<GtkSpinButton*>(w.mindraft_spin), a.min_drafts);
    gtk_combo_box_set_active_id(reinterpret_cast<GtkComboBox*>(w.w1vram_combo), a.dspark_w1_vram.c_str());
    gtk_toggle_button_set_active(reinterpret_cast<GtkToggleButton*>(w.dsgraphs_check), a.dspark_graphs ? 1 : 0);
    gtk_toggle_button_set_active(reinterpret_cast<GtkToggleButton*>(w.vhead6p2_check), a.vhead_6p2 ? 1 : 0);
    gtk_spin_button_set_value(reinterpret_cast<GtkSpinButton*>(w.loops_spin), a.loop_passes);
    gtk_toggle_button_set_active(reinterpret_cast<GtkToggleButton*>(w.suffix_check), a.suffix_spec ? 1 : 0);
    gtk_toggle_button_set_active(reinterpret_cast<GtkToggleButton*>(w.adaptblk_check), a.adaptive_blk ? 1 : 0);
    gtk_toggle_button_set_active(reinterpret_cast<GtkToggleButton*>(w.pcache_check), a.prefix_cache ? 1 : 0);
    gtk_toggle_button_set_active(reinterpret_cast<GtkToggleButton*>(w.graphs_check), a.cuda_graphs ? 1 : 0);
    gtk_toggle_button_set_active(reinterpret_cast<GtkToggleButton*>(w.phase_check), a.phase_trace ? 1 : 0);
    gtk_combo_box_set_active_id(reinterpret_cast<GtkComboBox*>(w.ctx_combo), std::to_string(a.max_ctx).c_str());
    gtk_combo_box_set_active_id(reinterpret_cast<GtkComboBox*>(w.kv_combo), a.kv8 ? "kv8" : "fp16");
    gtk_spin_button_set_value(reinterpret_cast<GtkSpinButton*>(w.batch_spin), a.batch_lanes);
    gtk_combo_box_set_active_id(reinterpret_cast<GtkComboBox*>(w.pfc_combo), std::to_string(a.pf_c).c_str());
    gtk_spin_button_set_value(reinterpret_cast<GtkSpinButton*>(w.temp_spin), a.temperature);
    gtk_spin_button_set_value(reinterpret_cast<GtkSpinButton*>(w.ttemp_spin), a.think_temp);
    gtk_spin_button_set_value(reinterpret_cast<GtkSpinButton*>(w.atemp_spin), a.ans_temp);
    gtk_spin_button_set_value(reinterpret_cast<GtkSpinButton*>(w.dynrange_spin), a.dyntemp_range);
    gtk_spin_button_set_value(reinterpret_cast<GtkSpinButton*>(w.dynexp_spin), a.dyntemp_exp);
    gtk_spin_button_set_value(reinterpret_cast<GtkSpinButton*>(w.lboost_spin), a.think_loop_boost);
    gtk_spin_button_set_value(reinterpret_cast<GtkSpinButton*>(w.lwin_spin), a.think_loop_window);
    gtk_spin_button_set_value(reinterpret_cast<GtkSpinButton*>(w.nmin_spin), a.think_novelty_min);
    gtk_spin_button_set_value(reinterpret_cast<GtkSpinButton*>(w.ngrace_spin), a.think_novelty_grace);
    gtk_spin_button_set_value(reinterpret_cast<GtkSpinButton*>(w.topp_spin), a.top_p);
    gtk_spin_button_set_value(reinterpret_cast<GtkSpinButton*>(w.topk_spin), a.top_k);
    gtk_spin_button_set_value(reinterpret_cast<GtkSpinButton*>(w.minp_spin), a.min_p);
    gtk_spin_button_set_value(reinterpret_cast<GtkSpinButton*>(w.rep_spin), a.repeat_penalty);
    gtk_spin_button_set_value(reinterpret_cast<GtkSpinButton*>(w.pres_spin), a.presence_penalty);
    gtk_spin_button_set_value(reinterpret_cast<GtkSpinButton*>(w.freq_spin), a.frequency_penalty);
    gtk_spin_button_set_value(reinterpret_cast<GtkSpinButton*>(w.lastn_spin), a.penalty_last_n);
    gtk_spin_button_set_value(reinterpret_cast<GtkSpinButton*>(w.maxtok_spin), a.max_tokens);
    gtk_spin_button_set_value(reinterpret_cast<GtkSpinButton*>(w.tbudget_spin), a.thinking_budget);
    gtk_spin_button_set_value(reinterpret_cast<GtkSpinButton*>(w.seed_spin), static_cast<double>(a.seed));
    gtk_entry_set_text(reinterpret_cast<GtkEntry*>(w.stop_entry), a.stop_seqs.c_str());
    gtk_toggle_button_set_active(reinterpret_cast<GtkToggleButton*>(w.tools_check), a.tool_calling ? 1 : 0);
    gtk_toggle_button_set_active(reinterpret_cast<GtkToggleButton*>(w.json_check), a.structured_json ? 1 : 0);
    gtk_entry_set_text(reinterpret_cast<GtkEntry*>(w.gpumask_entry), a.gpu_mask.c_str());
    gtk_combo_box_set_active_id(reinterpret_cast<GtkComboBox*>(w.ncard_combo), std::to_string(a.ncard).c_str());
    gtk_combo_box_set_active_id(reinterpret_cast<GtkComboBox*>(w.cardvram_combo), std::to_string(a.card_vram_mib).c_str());
    gtk_combo_box_set_active_id(reinterpret_cast<GtkComboBox*>(w.transport_combo), a.transport.c_str());
    gtk_toggle_button_set_active(reinterpret_cast<GtkToggleButton*>(w.ringf32_check), a.ring_f32 ? 1 : 0);
    gtk_spin_button_set_value(reinterpret_cast<GtkSpinButton*>(w.reserve_spin), a.gpu_reserve_mib);
    gtk_spin_button_set_value(reinterpret_cast<GtkSpinButton*>(w.expram_spin), a.expert_ram_gib);
    gtk_toggle_button_set_active(reinterpret_cast<GtkToggleButton*>(w.arena_check), a.arena ? 1 : 0);
    gtk_entry_set_text(reinterpret_cast<GtkEntry*>(w.route_entry), a.route_profile.c_str());
    gtk_entry_set_text(reinterpret_cast<GtkEntry*>(w.host_entry), a.host.c_str());
    gtk_spin_button_set_value(reinterpret_cast<GtkSpinButton*>(w.port_spin), a.port);
    gtk_entry_set_text(reinterpret_cast<GtkEntry*>(w.apikey_entry), a.api_key.c_str());
    g_app.applying_adv = false;
    update_vram_fit_ui();
}

static void on_reset_defaults(GtkWidget*, gpointer) {
    g_app.adv = AdvancedSettings{};
    apply_adv_to_ui(g_app.adv);
    append_chat_markup(std::string("<span foreground=\"") + col_info() + "\"><b>[↺ Reset Advanced Settings to defaults]</b></span>\n\n");
}

// -----------------------------------------------------------------------------
// Chat, Theme, Pin, System Prompt & Browser Launcher Callbacks
// -----------------------------------------------------------------------------
static void on_send_clicked(GtkWidget*, gpointer) {
    if (g_app.generating.load()) return;
    std::string prompt = get_buf_trimmed(g_app.input_buf);
    if (prompt.empty()) return;
    gtk_text_buffer_set_text(g_app.input_buf, "", 0);
    char* esc = g_markup_escape_text(prompt.c_str(), -1);
    append_chat_markup(std::string("<b>You:</b> ") + esc + "\n");
    g_free(esc);

    g_app.generating.store(true);
    g_app.cancel_gen.store(false);
    gtk_widget_set_sensitive(g_app.send_btn, 0);
    gtk_widget_set_sensitive(g_app.stop_btn, 1);

    int effort = gtk_combo_box_get_active(reinterpret_cast<GtkComboBox*>(g_app.effort_combo));
    bool show_th = gtk_toggle_button_get_active(reinterpret_cast<GtkToggleButton*>(g_app.show_think_check)) != 0;
    AdvancedSettings snap = read_adv_from_ui();
    std::thread(stream_chat_worker, prompt, effort, show_th, snap).detach();
}

static gboolean on_input_key(GtkWidget*, GdkEventKey* ev, gpointer) {
    if ((ev->keyval == GDK_KEY_Return || ev->keyval == GDK_KEY_KP_Enter) && !(ev->state & GDK_SHIFT_MASK)) {
        on_send_clicked(nullptr, nullptr);
        return 1;
    }
    return 0;
}

static void on_stop_gen(GtkWidget*, gpointer) { g_app.cancel_gen.store(true); }

static void on_copy_last(GtkWidget*, gpointer) {
    std::string rep;
    {
        std::lock_guard<std::mutex> lk(g_app.mu);
        rep = g_app.last_reply;
    }
    if (rep.empty()) return;
    GtkClipboard* cb = gtk_clipboard_get(gdk_atom_intern_static_string("CLIPBOARD"));
    if (cb) gtk_clipboard_set_text(cb, rep.c_str(), -1);
}

static void on_clear_chat(GtkWidget*, gpointer) {
    {
        std::lock_guard<std::mutex> lk(g_app.mu);
        g_app.history.clear();
        g_app.history_window_start = 0;
        g_app.last_reply.clear();
    }
    ensure_dir_recursive(xdg_data_dir());
    std::ofstream(history_path(), std::ios::trunc).close();
    gtk_text_buffer_set_text(g_app.chat_buf, "", 0);
    append_chat_markup("<b>⚡ Inkling 2 Pascal Studio</b>\n<span size=\"small\">Chat cleared.</span>\n\n");
}

static void on_quick_chip(GtkWidget*, gpointer prompt_cstr) {
    const char* txt = static_cast<const char*>(prompt_cstr);
    if (!txt || !g_app.input_buf) return;
    gtk_text_buffer_set_text(g_app.input_buf, txt, -1);
    gtk_widget_grab_focus(g_app.input_view);
}

static void on_sys_preset(GtkWidget*, gpointer prompt_cstr) {
    const char* txt = static_cast<const char*>(prompt_cstr);
    if (txt && g_app.sys_buf) gtk_text_buffer_set_text(g_app.sys_buf, txt, -1);
}

static void on_save_sys(GtkWidget*, gpointer) {
    std::string txt = get_buf_trimmed(g_app.sys_buf);
    save_system_prompt(txt.empty() ? std::string(kDefaultSysPrompt) : txt);
    append_chat_markup(std::string("<span foreground=\"") + col_ok() + "\"><b>[💾 Saved system prompt]</b></span>\n\n");
}

static void on_pin_clicked(GtkWidget*, gpointer) {
    g_app.pinned = !g_app.pinned;
    gtk_window_set_keep_above(reinterpret_cast<GtkWindow*>(g_app.window), g_app.pinned ? 1 : 0);
    if (g_app.pinned) {
        gtk_window_stick(reinterpret_cast<GtkWindow*>(g_app.window));
        gtk_button_set_label(reinterpret_cast<GtkButton*>(g_app.pin_btn), "📌 Pinned");
    } else {
        gtk_window_unstick(reinterpret_cast<GtkWindow*>(g_app.window));
        gtk_button_set_label(reinterpret_cast<GtkButton*>(g_app.pin_btn), "📌 Pin");
    }
}

static void on_theme_clicked(GtkWidget*, gpointer) {
    g_app.dark_theme = !g_app.dark_theme;
    apply_theme_css();
    auto apply_t = [&](GtkWidget* win) {
        if (!win) return;
        void* ctx = gtk_widget_get_style_context(win);
        gtk_style_context_remove_class(ctx, g_app.dark_theme ? "studio-light" : "studio-dark");
        gtk_style_context_add_class(ctx, g_app.dark_theme ? "studio-dark" : "studio-light");
    };
    apply_t(g_app.window);
    apply_t(g_app.popout_win);
    gtk_button_set_label(reinterpret_cast<GtkButton*>(g_app.theme_btn),
                         g_app.dark_theme ? "☀️ Light" : "🌙 Dark");
}

static void open_url_in_new_browser_window(const std::string& url) {
    pid_t pid = fork();
    if (pid == 0) {
        setsid();
        int devnull = open("/dev/null", O_RDWR);
        if (devnull >= 0) {
            dup2(devnull, STDOUT_FILENO);
            dup2(devnull, STDERR_FILENO);
            if (devnull > 2) close(devnull);
        }
        const char* browsers[] = {"firefox", "google-chrome", "chromium", "chromium-browser", "brave-browser"};
        for (const char* br : browsers) {
            execlp(br, br, "--new-window", url.c_str(), nullptr);
        }
        execlp("xdg-open", "xdg-open", url.c_str(), nullptr);
        _exit(0);
    }
}

static std::string resolve_local_dossier_uri() {
    std::vector<std::string> cands = {
        "./docs/INKLING2_PASCAL_ENGINEERING_DOSSIER.html",
        "../docs/INKLING2_PASCAL_ENGINEERING_DOSSIER.html",
    };
    char exe_buf[PATH_MAX];
    ssize_t elen = readlink("/proc/self/exe", exe_buf, sizeof(exe_buf) - 1);
    if (elen > 0) {
        exe_buf[elen] = '\0';
        std::string dir(exe_buf);
        size_t sl = dir.rfind('/');
        if (sl != std::string::npos) {
            std::string parent = dir.substr(0, sl);
            cands.push_back(parent + "/docs/INKLING2_PASCAL_ENGINEERING_DOSSIER.html");
            size_t sl2 = parent.rfind('/');
            if (sl2 != std::string::npos) {
                cands.push_back(parent.substr(0, sl2) + "/docs/INKLING2_PASCAL_ENGINEERING_DOSSIER.html");
            }
        }
    }
    for (const auto& c : cands) {
        if (access(c.c_str(), R_OK) == 0) {
            char resolved[PATH_MAX];
            if (realpath(c.c_str(), resolved)) {
                return std::string("file://") + resolved;
            }
        }
    }
    return "https://hypo30285.github.io/Inkling-2-Mini-Pascal-sFNX/INKLING2_PASCAL_ENGINEERING_DOSSIER.html";
}

static void on_open_browser(GtkWidget*, gpointer) {
    std::string url = "http://" + g_app.cfg.host + ":" + std::to_string(g_app.cfg.port) + "/";
    open_url_in_new_browser_window(url);
}

static void on_open_dossier(GtkWidget*, gpointer) {
    std::string target;
    {
        std::lock_guard<std::mutex> lk(g_app.mu);
        if (!g_app.detected_model.empty()) {
            target = "http://" + g_app.cfg.host + ":" + std::to_string(g_app.cfg.port) + "/dossier";
        }
    }
    if (target.empty()) target = resolve_local_dossier_uri();
    open_url_in_new_browser_window(target);
}

static void refresh_driver_check_ui(GtkWidget* = nullptr, gpointer = nullptr) {
    std::thread([]() {
        auto gpus = read_gpu_readings();
        auto da = run_live_driver_audit(gpus);
        std::ostringstream ss;
        ss << "Status: [" << da.status << "] " << da.badge
           << "  |  CUDA: " << (da.cuda_ver.empty() ? "n/a" : da.cuda_ver)
           << "  |  GPUs: " << gpus.size() << "\n" << da.summary;
        for (const auto& g : gpus) {
            char buf[160];
            std::snprintf(buf, sizeof(buf), "\n  GPU %d: %s — %d / %d MiB · %d°C · %.1fW",
                          g.index, g.name.c_str(), g.used_mib, g.total_mib, g.temp_c, g.watts);
            ss << buf;
        }
        std::string txt = ss.str();
        run_ui([txt]() {
            if (g_app.driver_live_lbl) gtk_label_set_text(reinterpret_cast<GtkLabel*>(g_app.driver_live_lbl), txt.c_str());
        });
    }).detach();
}

static gboolean on_telemetry_tick(gpointer) {
    std::thread([]() {
        HealthInfo hi = probe_server_health(g_app.cfg.host, g_app.cfg.port);
        auto gpus = read_gpu_readings();
        auto da = run_live_driver_audit(gpus);
        std::string spd;
        double d_acc = 0.0, d_tprd = 0.0;
        {
            std::lock_guard<std::mutex> lk(g_app.mu);
            if (hi.ready && !hi.model.empty()) {
                g_app.detected_model = hi.model;
            } else if (!hi.ready) {
                g_app.detected_model.clear();
            }
            if (hi.ready && hi.max_context > 0) g_app.detected_ctx = hi.max_context;
            if (hi.tg_tps > 0.0) {
                char sbuf[128];
                std::snprintf(sbuf, sizeof(sbuf), "⚡ %.1f tok/s · PP %.0f", hi.tg_tps, hi.pp_tps);
                g_app.last_speed_str = sbuf;
                g_app.last_dspark_acc = hi.dspark_acc;
                g_app.last_dspark_tprd = hi.dspark_tok_per_rd;
            }
            spd = g_app.last_speed_str;
            d_acc = g_app.last_dspark_acc;
            d_tprd = g_app.last_dspark_tprd;
        }

        std::string badge = hi.ready
            ? ("🟢 " + g_app.cfg.host + ":" + std::to_string(g_app.cfg.port) + " · " + hi.model +
               " (" + std::to_string(hi.max_context / 1024) + "K " + (hi.kv8 ? "KV8" : "FP16") + ")")
            : ("⚪ Offline (" + g_app.cfg.host + ":" + std::to_string(g_app.cfg.port) + ") — choose Mode & click ⚡ Apply");

        std::string drv_p2p = da.badge + " · " + (hi.transport.empty() ? "P2P:auto" : hi.transport);
        char ds_buf[96];
        if (d_acc > 0.0) std::snprintf(ds_buf, sizeof(ds_buf), "DSpark: %.0f%% (%.1f t/rd)", d_acc * 100.0, d_tprd);
        else std::snprintf(ds_buf, sizeof(ds_buf), "DSpark: %s", hi.dspark_enabled ? "Ready" : "Standby");
        std::string ds_str = ds_buf;

        std::string ready_model = hi.ready ? hi.model : "";
        run_ui([gpus, badge, drv_p2p, spd, ds_str, ready_model]() {
            if (!ready_model.empty() && !g_app.mode_synced && g_app.mode_combo) {
                g_app.mode_synced = true;
                std::string low = to_lower_ascii(ready_model);
                const char* pid_match = nullptr;
                if (low.find("pf-opt") != std::string::npos && low.find("2xp6000") != std::string::npos) pid_match = "2xp6000-pf-opt";
                else if (low.find("pf-q4_1") != std::string::npos && low.find("2xp6000") != std::string::npos) pid_match = "2xp6000-pf-q4_1";
                else if (low.find("pf-q8_0") != std::string::npos && low.find("2xp6000") != std::string::npos) pid_match = "2xp6000-pf-q8_0";
                else if (low.find("pf-q4_1") != std::string::npos && low.find("1080ti") != std::string::npos) pid_match = "2x1080ti-pf-q4_1";
                else if (low.find("q4_1") != std::string::npos && low.find("2xp6000") != std::string::npos) pid_match = "2xp6000-q4_1";
                else if (low.find("q8_0") != std::string::npos && low.find("2xp6000") != std::string::npos) pid_match = "2xp6000-q8_0";
                else if (low.find("optimum") != std::string::npos && low.find("2xp6000") != std::string::npos) pid_match = "2xp6000-opt";
                else if (low.find("1xp6000") != std::string::npos) pid_match = "1xp6000-opt";
                else if (low.find("1080ti") != std::string::npos) pid_match = "2x1080ti-q4_1";
                if (pid_match) gtk_combo_box_set_active_id(reinterpret_cast<GtkComboBox*>(g_app.mode_combo), pid_match);
            }
            if (!gpus.empty() && g_app.gpu0_bar && g_app.gpu0_lbl) {
                const auto& g = gpus[0];
                double frac = std::min(1.0, static_cast<double>(g.used_mib) / std::max(1, g.total_mib));
                char l[128];
                std::snprintf(l, sizeof(l), "G0 %s: %d/%dM · %d°C · %.0fW", g.name.c_str(), g.used_mib, g.total_mib, g.temp_c, g.watts);
                gtk_label_set_text(reinterpret_cast<GtkLabel*>(g_app.gpu0_lbl), l);
                gtk_progress_bar_set_fraction(reinterpret_cast<GtkProgressBar*>(g_app.gpu0_bar), frac);
            }
            if (gpus.size() >= 2 && g_app.gpu1_box && g_app.gpu1_bar && g_app.gpu1_lbl) {
                gtk_widget_show(g_app.gpu1_box);
                const auto& g = gpus[1];
                double frac = std::min(1.0, static_cast<double>(g.used_mib) / std::max(1, g.total_mib));
                char l[128];
                std::snprintf(l, sizeof(l), "G1 %s: %d/%dM · %d°C · %.0fW", g.name.c_str(), g.used_mib, g.total_mib, g.temp_c, g.watts);
                gtk_label_set_text(reinterpret_cast<GtkLabel*>(g_app.gpu1_lbl), l);
                gtk_progress_bar_set_fraction(reinterpret_cast<GtkProgressBar*>(g_app.gpu1_bar), frac);
            } else if (g_app.gpu1_box) {
                gtk_widget_hide(g_app.gpu1_box);
            }
            if (g_app.drv_badge_lbl) gtk_label_set_text(reinterpret_cast<GtkLabel*>(g_app.drv_badge_lbl), drv_p2p.c_str());
            if (g_app.speed_lbl)     gtk_label_set_text(reinterpret_cast<GtkLabel*>(g_app.speed_lbl), spd.c_str());
            if (g_app.dspark_lbl)    gtk_label_set_text(reinterpret_cast<GtkLabel*>(g_app.dspark_lbl), ds_str.c_str());
            if (g_app.status_label)  gtk_label_set_text(reinterpret_cast<GtkLabel*>(g_app.status_label), badge.c_str());
        });
    }).detach();
    return 1;
}

// -----------------------------------------------------------------------------
// Build Tab 2: Advanced Settings (All 4 Grouped Sections)
// -----------------------------------------------------------------------------
static GtkWidget* add_grid_row(GtkWidget* grid, int row, const char* label, GtkWidget* widget) {
    GtkWidget* lbl = gtk_label_new(label);
    gtk_label_set_xalign(reinterpret_cast<GtkLabel*>(lbl), 0.0f);
    gtk_widget_set_hexpand(widget, 1);
    gtk_grid_attach(reinterpret_cast<GtkGrid*>(grid), lbl, 0, row, 1, 1);
    gtk_grid_attach(reinterpret_cast<GtkGrid*>(grid), widget, 1, row, 1, 1);
    return widget;
}

static GtkWidget* make_entry_with_browse(GtkWidget*& entry_out, const std::string& init) {
    GtkWidget* box = gtk_box_new(GTK_ORIENTATION_HORIZONTAL, 4);
    entry_out = gtk_entry_new();
    gtk_entry_set_text(reinterpret_cast<GtkEntry*>(entry_out), init.c_str());
    GtkWidget* btn = gtk_button_new_with_label("📁");
    g_signal_connect_data(btn, "clicked", reinterpret_cast<void*>(on_browse_file), entry_out, nullptr, 0);
    gtk_box_pack_start(reinterpret_cast<GtkBox*>(box), entry_out, 1, 1, 0);
    gtk_box_pack_start(reinterpret_cast<GtkBox*>(box), btn, 0, 0, 0);
    return box;
}

static GtkWidget* build_advanced_settings_tab() {
    auto& w = g_app.adv_w;
    GtkWidget* sc = gtk_scrolled_window_new(nullptr, nullptr);
    gtk_scrolled_window_set_policy(reinterpret_cast<GtkScrolledWindow*>(sc), GTK_POLICY_AUTOMATIC, GTK_POLICY_AUTOMATIC);
    GtkWidget* outer = gtk_box_new(GTK_ORIENTATION_VERTICAL, 8);
    gtk_container_set_border_width(reinterpret_cast<GtkContainer*>(outer), 8);
    gtk_container_add(reinterpret_cast<GtkContainer*>(sc), outer);

    // Live Per-Card VRAM Fit Meter
    GtkWidget* vf_frame = gtk_frame_new(" 📊 Live Per-Card VRAM Fit Meter ");
    GtkWidget* vf_box = gtk_box_new(GTK_ORIENTATION_VERTICAL, 4);
    gtk_container_set_border_width(reinterpret_cast<GtkContainer*>(vf_box), 6);
    w.vram_bar = gtk_progress_bar_new();
    gtk_progress_bar_set_show_text(reinterpret_cast<GtkProgressBar*>(w.vram_bar), 1);
    w.vram_lbl = gtk_label_new("Calculating VRAM fit...");
    gtk_label_set_xalign(reinterpret_cast<GtkLabel*>(w.vram_lbl), 0.0f);
    gtk_box_pack_start(reinterpret_cast<GtkBox*>(vf_box), w.vram_bar, 0, 1, 0);
    gtk_box_pack_start(reinterpret_cast<GtkBox*>(vf_box), w.vram_lbl, 0, 1, 0);
    gtk_container_add(reinterpret_cast<GtkContainer*>(vf_frame), vf_box);
    gtk_box_pack_start(reinterpret_cast<GtkBox*>(outer), vf_frame, 0, 1, 0);

    // Section 1: Model & Speculation
    GtkWidget* f1 = gtk_frame_new(" 1. Model & Speculation (DSpark) ");
    GtkWidget* g1 = gtk_grid_new();
    gtk_grid_set_row_spacing(reinterpret_cast<GtkGrid*>(g1), 5);
    gtk_grid_set_column_spacing(reinterpret_cast<GtkGrid*>(g1), 8);
    gtk_container_set_border_width(reinterpret_cast<GtkContainer*>(g1), 6);
    add_grid_row(g1, 0, "Model .gguf:", make_entry_with_browse(w.model_entry, g_app.adv.model_path));

    w.model_size_combo = gtk_combo_box_text_new();
    gtk_combo_box_text_append(reinterpret_cast<GtkComboBoxText*>(w.model_size_combo), "25.91", "Inkling-2-Mini PF-Q8_0 / Q8_0 (25.91 GiB)");
    gtk_combo_box_text_append(reinterpret_cast<GtkComboBoxText*>(w.model_size_combo), "21.88", "Inkling-2-Mini-Q6_K (21.88 GiB)");
    gtk_combo_box_text_append(reinterpret_cast<GtkComboBoxText*>(w.model_size_combo), "19.62", "Inkling-2-Mini-P6000-Optimum (19.62 GiB)");
    gtk_combo_box_text_append(reinterpret_cast<GtkComboBoxText*>(w.model_size_combo), "18.61", "Inkling-2-Mini PF-P6000-Optimum Loop-Aware (18.61 GiB)");
    gtk_combo_box_text_append(reinterpret_cast<GtkComboBoxText*>(w.model_size_combo), "14.98", "Inkling-2-Mini PF-Q4_1 v2 / GP104-Q4_1 (14.98 GiB)");
    gtk_combo_box_text_append(reinterpret_cast<GtkComboBoxText*>(w.model_size_combo), "17.13", "Inkling-2-Mini PF-Q4_1 Legacy F32-head (17.13 GiB)");
    gtk_combo_box_text_append(reinterpret_cast<GtkComboBoxText*>(w.model_size_combo), "14.51", "Inkling-2-Mini-Pascal-GP104-Q4_0 (14.51 GiB)");
    gtk_combo_box_set_active_id(reinterpret_cast<GtkComboBox*>(w.model_size_combo), "19.62");
    g_signal_connect_data(w.model_size_combo, "changed", reinterpret_cast<void*>(update_vram_fit_ui), nullptr, nullptr, 0);
    add_grid_row(g1, 1, "Model Size Profile:", w.model_size_combo);

    add_grid_row(g1, 2, "DSpark Drafter .gguf:", make_entry_with_browse(w.dspark_entry, g_app.adv.dspark_path));

    GtkWidget* ds_flags = gtk_box_new(GTK_ORIENTATION_HORIZONTAL, 8);
    w.dspark_check = gtk_check_button_new_with_label("Enable DSpark");
    w.graphs_check = gtk_check_button_new_with_label("CUDA Graphs");
    w.phase_check  = gtk_check_button_new_with_label("INK_PHASE_TRACE");
    g_signal_connect_data(w.dspark_check, "toggled", reinterpret_cast<void*>(update_vram_fit_ui), nullptr, nullptr, 0);
    w.dsgraphs_check = gtk_check_button_new_with_label("DSpark Graphs");
    w.vhead6p2_check = gtk_check_button_new_with_label("6+2 LM Head");
    gtk_box_pack_start(reinterpret_cast<GtkBox*>(ds_flags), w.dspark_check, 0, 0, 0);
    gtk_box_pack_start(reinterpret_cast<GtkBox*>(ds_flags), w.graphs_check, 0, 0, 0);
    gtk_box_pack_start(reinterpret_cast<GtkBox*>(ds_flags), w.dsgraphs_check, 0, 0, 0);
    gtk_box_pack_start(reinterpret_cast<GtkBox*>(ds_flags), w.vhead6p2_check, 0, 0, 0);
    gtk_box_pack_start(reinterpret_cast<GtkBox*>(ds_flags), w.phase_check, 0, 0, 0);
    add_grid_row(g1, 3, "Engine Toggles:", ds_flags);

    GtkWidget* ds_nums = gtk_box_new(GTK_ORIENTATION_HORIZONTAL, 6);
    w.dblock_spin   = gtk_spin_button_new_with_range(1, 8, 1);
    w.pmin_spin     = gtk_spin_button_new_with_range(0.0, 1.0, 0.05); gtk_spin_button_set_digits(reinterpret_cast<GtkSpinButton*>(w.pmin_spin), 2);
    w.pcum_spin     = gtk_spin_button_new_with_range(0.0, 1.0, 0.05); gtk_spin_button_set_digits(reinterpret_cast<GtkSpinButton*>(w.pcum_spin), 2);
    w.mindraft_spin = gtk_spin_button_new_with_range(0, 7, 1);
    w.w1vram_combo  = gtk_combo_box_text_new();
    gtk_combo_box_text_append(reinterpret_cast<GtkComboBoxText*>(w.w1vram_combo), "auto", "auto");
    gtk_combo_box_text_append(reinterpret_cast<GtkComboBoxText*>(w.w1vram_combo), "1",    "vram");
    gtk_combo_box_text_append(reinterpret_cast<GtkComboBoxText*>(w.w1vram_combo), "0",    "host");
    gtk_box_pack_start(reinterpret_cast<GtkBox*>(ds_nums), gtk_label_new("block:"), 0, 0, 0);
    gtk_box_pack_start(reinterpret_cast<GtkBox*>(ds_nums), w.dblock_spin, 0, 0, 0);
    gtk_box_pack_start(reinterpret_cast<GtkBox*>(ds_nums), gtk_label_new("p_min:"), 0, 0, 0);
    gtk_box_pack_start(reinterpret_cast<GtkBox*>(ds_nums), w.pmin_spin, 0, 0, 0);
    gtk_box_pack_start(reinterpret_cast<GtkBox*>(ds_nums), gtk_label_new("p_cum:"), 0, 0, 0);
    gtk_box_pack_start(reinterpret_cast<GtkBox*>(ds_nums), w.pcum_spin, 0, 0, 0);
    gtk_box_pack_start(reinterpret_cast<GtkBox*>(ds_nums), gtk_label_new("min_drafts:"), 0, 0, 0);
    gtk_box_pack_start(reinterpret_cast<GtkBox*>(ds_nums), w.mindraft_spin, 0, 0, 0);
    gtk_box_pack_start(reinterpret_cast<GtkBox*>(ds_nums), gtk_label_new("w1_vram:"), 0, 0, 0);
    gtk_box_pack_start(reinterpret_cast<GtkBox*>(ds_nums), w.w1vram_combo, 0, 0, 0);
    add_grid_row(g1, 4, "DSpark Tuning:", ds_nums);

    GtkWidget* v13_row = gtk_box_new(GTK_ORIENTATION_HORIZONTAL, 8);
    w.loops_spin = gtk_spin_button_new_with_range(0, 6, 1);
    w.suffix_check = gtk_check_button_new_with_label("4-Gram Suffix");
    w.adaptblk_check = gtk_check_button_new_with_label("Adaptive Horizon");
    w.pcache_check = gtk_check_button_new_with_label("Prefix Cache");
    gtk_box_pack_start(reinterpret_cast<GtkBox*>(v13_row), gtk_label_new("Loop Passes (0=auto):"), 0, 0, 0);
    gtk_box_pack_start(reinterpret_cast<GtkBox*>(v13_row), w.loops_spin, 0, 0, 0);
    gtk_box_pack_start(reinterpret_cast<GtkBox*>(v13_row), w.suffix_check, 0, 0, 0);
    gtk_box_pack_start(reinterpret_cast<GtkBox*>(v13_row), w.adaptblk_check, 0, 0, 0);
    gtk_box_pack_start(reinterpret_cast<GtkBox*>(v13_row), w.pcache_check, 0, 0, 0);
    add_grid_row(g1, 5, "v1.3 Cascade/Loop:", v13_row);
    gtk_container_add(reinterpret_cast<GtkContainer*>(f1), g1);
    gtk_box_pack_start(reinterpret_cast<GtkBox*>(outer), f1, 0, 1, 0);

    // Section 2: Context & KV
    GtkWidget* f2 = gtk_frame_new(" 2. Context & KV Cache ");
    GtkWidget* g2 = gtk_grid_new();
    gtk_grid_set_row_spacing(reinterpret_cast<GtkGrid*>(g2), 5);
    gtk_grid_set_column_spacing(reinterpret_cast<GtkGrid*>(g2), 8);
    gtk_container_set_border_width(reinterpret_cast<GtkContainer*>(g2), 6);

    w.ctx_combo = gtk_combo_box_text_new();
    const char* ctx_ids[]  = {"4096","8192","16384","32768","65536","131072","262144"};
    const char* ctx_lbls[] = {"4K (4,096)","8K (8,192)","16K (16,384)","32K (32,768)","64K (65,536)","131K (131,072)","262K (262,144)"};
    for (int i = 0; i < 7; ++i) gtk_combo_box_text_append(reinterpret_cast<GtkComboBoxText*>(w.ctx_combo), ctx_ids[i], ctx_lbls[i]);
    g_signal_connect_data(w.ctx_combo, "changed", reinterpret_cast<void*>(update_vram_fit_ui), nullptr, nullptr, 0);
    add_grid_row(g2, 0, "Context Length:", w.ctx_combo);

    w.kv_combo = gtk_combo_box_text_new();
    gtk_combo_box_text_append(reinterpret_cast<GtkComboBoxText*>(w.kv_combo), "fp16", "FP16 (Full Precision KV)");
    gtk_combo_box_text_append(reinterpret_cast<GtkComboBoxText*>(w.kv_combo), "kv8",  "KV8 (INT8 Per-Head — Halves KV VRAM)");
    g_signal_connect_data(w.kv_combo, "changed", reinterpret_cast<void*>(update_vram_fit_ui), nullptr, nullptr, 0);
    add_grid_row(g2, 1, "KV Precision:", w.kv_combo);

    GtkWidget* bp_row = gtk_box_new(GTK_ORIENTATION_HORIZONTAL, 8);
    w.batch_spin = gtk_spin_button_new_with_range(1, 8, 1);
    w.pfc_combo = gtk_combo_box_text_new();
    gtk_combo_box_text_append(reinterpret_cast<GtkComboBoxText*>(w.pfc_combo), "64",  "PF_C = 64");
    gtk_combo_box_text_append(reinterpret_cast<GtkComboBoxText*>(w.pfc_combo), "128", "PF_C = 128");
    gtk_combo_box_text_append(reinterpret_cast<GtkComboBoxText*>(w.pfc_combo), "256", "PF_C = 256");
    gtk_box_pack_start(reinterpret_cast<GtkBox*>(bp_row), gtk_label_new("Batch Lanes (1..8):"), 0, 0, 0);
    gtk_box_pack_start(reinterpret_cast<GtkBox*>(bp_row), w.batch_spin, 0, 0, 0);
    gtk_box_pack_start(reinterpret_cast<GtkBox*>(bp_row), gtk_label_new("Prefill Chunk:"), 0, 0, 0);
    gtk_box_pack_start(reinterpret_cast<GtkBox*>(bp_row), w.pfc_combo, 0, 0, 0);
    add_grid_row(g2, 2, "Batch & Prefill:", bp_row);
    gtk_container_add(reinterpret_cast<GtkContainer*>(f2), g2);
    gtk_box_pack_start(reinterpret_cast<GtkBox*>(outer), f2, 0, 1, 0);

    // Section 3: Sampling & Decoding
    GtkWidget* f3 = gtk_frame_new(" 3. Sampling & Decoding ");
    GtkWidget* g3 = gtk_grid_new();
    gtk_grid_set_row_spacing(reinterpret_cast<GtkGrid*>(g3), 5);
    gtk_grid_set_column_spacing(reinterpret_cast<GtkGrid*>(g3), 8);
    gtk_container_set_border_width(reinterpret_cast<GtkContainer*>(g3), 6);

    GtkWidget* r_temp = gtk_box_new(GTK_ORIENTATION_HORIZONTAL, 6);
    w.temp_spin  = gtk_spin_button_new_with_range(0.0, 2.0, 0.05); gtk_spin_button_set_digits(reinterpret_cast<GtkSpinButton*>(w.temp_spin), 2);
    w.ttemp_spin = gtk_spin_button_new_with_range(0.0, 2.0, 0.05); gtk_spin_button_set_digits(reinterpret_cast<GtkSpinButton*>(w.ttemp_spin), 2);
    w.atemp_spin = gtk_spin_button_new_with_range(0.0, 2.0, 0.05); gtk_spin_button_set_digits(reinterpret_cast<GtkSpinButton*>(w.atemp_spin), 2);
    gtk_box_pack_start(reinterpret_cast<GtkBox*>(r_temp), gtk_label_new("Temp:"), 0, 0, 0);
    gtk_box_pack_start(reinterpret_cast<GtkBox*>(r_temp), w.temp_spin, 0, 0, 0);
    gtk_box_pack_start(reinterpret_cast<GtkBox*>(r_temp), gtk_label_new("Think Temp:"), 0, 0, 0);
    gtk_box_pack_start(reinterpret_cast<GtkBox*>(r_temp), w.ttemp_spin, 0, 0, 0);
    gtk_box_pack_start(reinterpret_cast<GtkBox*>(r_temp), gtk_label_new("Answer Temp:"), 0, 0, 0);
    gtk_box_pack_start(reinterpret_cast<GtkBox*>(r_temp), w.atemp_spin, 0, 0, 0);
    add_grid_row(g3, 0, "Temperatures:", r_temp);

    GtkWidget* r_dyn = gtk_box_new(GTK_ORIENTATION_HORIZONTAL, 6);
    w.dynrange_spin = gtk_spin_button_new_with_range(0.0, 1.0, 0.05); gtk_spin_button_set_digits(reinterpret_cast<GtkSpinButton*>(w.dynrange_spin), 2);
    w.dynexp_spin   = gtk_spin_button_new_with_range(0.1, 3.0, 0.10); gtk_spin_button_set_digits(reinterpret_cast<GtkSpinButton*>(w.dynexp_spin), 2);
    gtk_box_pack_start(reinterpret_cast<GtkBox*>(r_dyn), gtk_label_new("DynTemp Range:"), 0, 0, 0);
    gtk_box_pack_start(reinterpret_cast<GtkBox*>(r_dyn), w.dynrange_spin, 0, 0, 0);
    gtk_box_pack_start(reinterpret_cast<GtkBox*>(r_dyn), gtk_label_new("DynTemp Exp:"), 0, 0, 0);
    gtk_box_pack_start(reinterpret_cast<GtkBox*>(r_dyn), w.dynexp_spin, 0, 0, 0);
    add_grid_row(g3, 1, "Entropy DynTemp:", r_dyn);

    GtkWidget* r_lg = gtk_box_new(GTK_ORIENTATION_HORIZONTAL, 6);
    w.lboost_spin = gtk_spin_button_new_with_range(0.0, 0.5, 0.05); gtk_spin_button_set_digits(reinterpret_cast<GtkSpinButton*>(w.lboost_spin), 2);
    w.lwin_spin   = gtk_spin_button_new_with_range(0, 24576, 256);
    w.nmin_spin   = gtk_spin_button_new_with_range(0.0, 0.9, 0.02); gtk_spin_button_set_digits(reinterpret_cast<GtkSpinButton*>(w.nmin_spin), 2);
    w.ngrace_spin = gtk_spin_button_new_with_range(0, 8192, 128);
    gtk_box_pack_start(reinterpret_cast<GtkBox*>(r_lg), gtk_label_new("Boost:"), 0, 0, 0);
    gtk_box_pack_start(reinterpret_cast<GtkBox*>(r_lg), w.lboost_spin, 0, 0, 0);
    gtk_box_pack_start(reinterpret_cast<GtkBox*>(r_lg), gtk_label_new("Win:"), 0, 0, 0);
    gtk_box_pack_start(reinterpret_cast<GtkBox*>(r_lg), w.lwin_spin, 0, 0, 0);
    gtk_box_pack_start(reinterpret_cast<GtkBox*>(r_lg), gtk_label_new("NovMin:"), 0, 0, 0);
    gtk_box_pack_start(reinterpret_cast<GtkBox*>(r_lg), w.nmin_spin, 0, 0, 0);
    gtk_box_pack_start(reinterpret_cast<GtkBox*>(r_lg), gtk_label_new("Grace:"), 0, 0, 0);
    gtk_box_pack_start(reinterpret_cast<GtkBox*>(r_lg), w.ngrace_spin, 0, 0, 0);
    add_grid_row(g3, 2, "Long-Loop Guard:", r_lg);

    GtkWidget* r_pk = gtk_box_new(GTK_ORIENTATION_HORIZONTAL, 6);
    w.topp_spin = gtk_spin_button_new_with_range(0.0, 1.0, 0.01); gtk_spin_button_set_digits(reinterpret_cast<GtkSpinButton*>(w.topp_spin), 2);
    w.topk_spin = gtk_spin_button_new_with_range(0, 500, 1);
    w.minp_spin = gtk_spin_button_new_with_range(0.0, 1.0, 0.01); gtk_spin_button_set_digits(reinterpret_cast<GtkSpinButton*>(w.minp_spin), 2);
    gtk_box_pack_start(reinterpret_cast<GtkBox*>(r_pk), gtk_label_new("Top-P:"), 0, 0, 0);
    gtk_box_pack_start(reinterpret_cast<GtkBox*>(r_pk), w.topp_spin, 0, 0, 0);
    gtk_box_pack_start(reinterpret_cast<GtkBox*>(r_pk), gtk_label_new("Top-K:"), 0, 0, 0);
    gtk_box_pack_start(reinterpret_cast<GtkBox*>(r_pk), w.topk_spin, 0, 0, 0);
    gtk_box_pack_start(reinterpret_cast<GtkBox*>(r_pk), gtk_label_new("Min-P:"), 0, 0, 0);
    gtk_box_pack_start(reinterpret_cast<GtkBox*>(r_pk), w.minp_spin, 0, 0, 0);
    add_grid_row(g3, 3, "Top-P / K / Min-P:", r_pk);

    GtkWidget* r_pen = gtk_box_new(GTK_ORIENTATION_HORIZONTAL, 6);
    w.rep_spin   = gtk_spin_button_new_with_range(0.5, 2.0, 0.05); gtk_spin_button_set_digits(reinterpret_cast<GtkSpinButton*>(w.rep_spin), 2);
    w.pres_spin  = gtk_spin_button_new_with_range(-2.0, 2.0, 0.05); gtk_spin_button_set_digits(reinterpret_cast<GtkSpinButton*>(w.pres_spin), 2);
    w.freq_spin  = gtk_spin_button_new_with_range(-2.0, 2.0, 0.05); gtk_spin_button_set_digits(reinterpret_cast<GtkSpinButton*>(w.freq_spin), 2);
    w.lastn_spin = gtk_spin_button_new_with_range(0, 8192, 16);
    gtk_box_pack_start(reinterpret_cast<GtkBox*>(r_pen), gtk_label_new("Rep:"), 0, 0, 0);
    gtk_box_pack_start(reinterpret_cast<GtkBox*>(r_pen), w.rep_spin, 0, 0, 0);
    gtk_box_pack_start(reinterpret_cast<GtkBox*>(r_pen), gtk_label_new("Pres:"), 0, 0, 0);
    gtk_box_pack_start(reinterpret_cast<GtkBox*>(r_pen), w.pres_spin, 0, 0, 0);
    gtk_box_pack_start(reinterpret_cast<GtkBox*>(r_pen), gtk_label_new("Freq:"), 0, 0, 0);
    gtk_box_pack_start(reinterpret_cast<GtkBox*>(r_pen), w.freq_spin, 0, 0, 0);
    gtk_box_pack_start(reinterpret_cast<GtkBox*>(r_pen), gtk_label_new("Last-N:"), 0, 0, 0);
    gtk_box_pack_start(reinterpret_cast<GtkBox*>(r_pen), w.lastn_spin, 0, 0, 0);
    add_grid_row(g3, 4, "Penalties:", r_pen);

    GtkWidget* r_tok = gtk_box_new(GTK_ORIENTATION_HORIZONTAL, 6);
    w.maxtok_spin  = gtk_spin_button_new_with_range(16, 131072, 256);
    w.tbudget_spin = gtk_spin_button_new_with_range(0, 131072, 512);
    w.seed_spin    = gtk_spin_button_new_with_range(0, 2147483647, 1);
    gtk_box_pack_start(reinterpret_cast<GtkBox*>(r_tok), gtk_label_new("Max Out:"), 0, 0, 0);
    gtk_box_pack_start(reinterpret_cast<GtkBox*>(r_tok), w.maxtok_spin, 0, 0, 0);
    gtk_box_pack_start(reinterpret_cast<GtkBox*>(r_tok), gtk_label_new("Think Budget:"), 0, 0, 0);
    gtk_box_pack_start(reinterpret_cast<GtkBox*>(r_tok), w.tbudget_spin, 0, 0, 0);
    gtk_box_pack_start(reinterpret_cast<GtkBox*>(r_tok), gtk_label_new("Seed:"), 0, 0, 0);
    gtk_box_pack_start(reinterpret_cast<GtkBox*>(r_tok), w.seed_spin, 0, 0, 0);
    add_grid_row(g3, 5, "Tokens & Seed:", r_tok);

    w.stop_entry = gtk_entry_new();
    gtk_entry_set_placeholder_text(reinterpret_cast<GtkEntry*>(w.stop_entry), "Optional comma-separated stop sequences");
    add_grid_row(g3, 6, "Stop Sequences:", w.stop_entry);

    GtkWidget* r_tj = gtk_box_new(GTK_ORIENTATION_HORIZONTAL, 10);
    w.tools_check = gtk_check_button_new_with_label("Enable Tool Calling");
    w.json_check  = gtk_check_button_new_with_label("Structured JSON Output");
    gtk_box_pack_start(reinterpret_cast<GtkBox*>(r_tj), w.tools_check, 0, 0, 0);
    gtk_box_pack_start(reinterpret_cast<GtkBox*>(r_tj), w.json_check, 0, 0, 0);
    add_grid_row(g3, 7, "Tools & Format:", r_tj);
    gtk_container_add(reinterpret_cast<GtkContainer*>(f3), g3);
    gtk_box_pack_start(reinterpret_cast<GtkBox*>(outer), f3, 0, 1, 0);

    // Section 4: Pascal Hardware & P2P
    GtkWidget* f4 = gtk_frame_new(" 4. Pascal Hardware & P2P ");
    GtkWidget* g4 = gtk_grid_new();
    gtk_grid_set_row_spacing(reinterpret_cast<GtkGrid*>(g4), 5);
    gtk_grid_set_column_spacing(reinterpret_cast<GtkGrid*>(g4), 8);
    gtk_container_set_border_width(reinterpret_cast<GtkContainer*>(g4), 6);

    GtkWidget* r_gpu = gtk_box_new(GTK_ORIENTATION_HORIZONTAL, 6);
    w.gpumask_entry = gtk_entry_new();
    w.ncard_combo = gtk_combo_box_text_new();
    for (const char* n : {"1","2","4","8"}) gtk_combo_box_text_append(reinterpret_cast<GtkComboBoxText*>(w.ncard_combo), n, n);
    w.cardvram_combo = gtk_combo_box_text_new();
    gtk_combo_box_text_append(reinterpret_cast<GtkComboBoxText*>(w.cardvram_combo), "8192",  "8 GB (GP104)");
    gtk_combo_box_text_append(reinterpret_cast<GtkComboBoxText*>(w.cardvram_combo), "11264", "11 GB (1080 Ti)");
    gtk_combo_box_text_append(reinterpret_cast<GtkComboBoxText*>(w.cardvram_combo), "12288", "12 GB (Titan Xp)");
    gtk_combo_box_text_append(reinterpret_cast<GtkComboBoxText*>(w.cardvram_combo), "16384", "16 GB (P5000)");
    gtk_combo_box_text_append(reinterpret_cast<GtkComboBoxText*>(w.cardvram_combo), "24576", "24 GB (P6000/P40)");
    g_signal_connect_data(w.ncard_combo, "changed", reinterpret_cast<void*>(update_vram_fit_ui), nullptr, nullptr, 0);
    g_signal_connect_data(w.cardvram_combo, "changed", reinterpret_cast<void*>(update_vram_fit_ui), nullptr, nullptr, 0);
    gtk_box_pack_start(reinterpret_cast<GtkBox*>(r_gpu), w.gpumask_entry, 1, 1, 0);
    gtk_box_pack_start(reinterpret_cast<GtkBox*>(r_gpu), gtk_label_new("NCARD:"), 0, 0, 0);
    gtk_box_pack_start(reinterpret_cast<GtkBox*>(r_gpu), w.ncard_combo, 0, 0, 0);
    gtk_box_pack_start(reinterpret_cast<GtkBox*>(r_gpu), w.cardvram_combo, 0, 0, 0);
    add_grid_row(g4, 0, "CUDA_VISIBLE_DEVICES:", r_gpu);

    GtkWidget* r_p2p = gtk_box_new(GTK_ORIENTATION_HORIZONTAL, 8);
    w.transport_combo = gtk_combo_box_text_new();
    gtk_combo_box_text_append(reinterpret_cast<GtkComboBoxText*>(w.transport_combo), "auto", "auto (BAR1 P2P -> Host UVA)");
    gtk_combo_box_text_append(reinterpret_cast<GtkComboBoxText*>(w.transport_combo), "bar1", "bar1 (Direct BAR1 P2P)");
    gtk_combo_box_text_append(reinterpret_cast<GtkComboBoxText*>(w.transport_combo), "host", "host (Pinned-Host UVA)");
    w.ringf32_check = gtk_check_button_new_with_label("INK_RING_F32 (Exact FP32 Wire)");
    gtk_box_pack_start(reinterpret_cast<GtkBox*>(r_p2p), w.transport_combo, 1, 1, 0);
    gtk_box_pack_start(reinterpret_cast<GtkBox*>(r_p2p), w.ringf32_check, 0, 0, 0);
    add_grid_row(g4, 1, "P2P Transport:", r_p2p);

    GtkWidget* r_mem = gtk_box_new(GTK_ORIENTATION_HORIZONTAL, 6);
    w.reserve_spin = gtk_spin_button_new_with_range(256, 8192, 128);
    w.expram_spin  = gtk_spin_button_new_with_range(-1.0, 64.0, 0.5); gtk_spin_button_set_digits(reinterpret_cast<GtkSpinButton*>(w.expram_spin), 1);
    w.arena_check  = gtk_check_button_new_with_label("Arena ExpertCache");
    g_signal_connect_data(w.reserve_spin, "value-changed", reinterpret_cast<void*>(update_vram_fit_ui), nullptr, nullptr, 0);
    g_signal_connect_data(w.expram_spin, "value-changed", reinterpret_cast<void*>(update_vram_fit_ui), nullptr, nullptr, 0);
    gtk_box_pack_start(reinterpret_cast<GtkBox*>(r_mem), gtk_label_new("Reserve MiB:"), 0, 0, 0);
    gtk_box_pack_start(reinterpret_cast<GtkBox*>(r_mem), w.reserve_spin, 0, 0, 0);
    gtk_box_pack_start(reinterpret_cast<GtkBox*>(r_mem), gtk_label_new("Expert RAM GiB (-1=auto):"), 0, 0, 0);
    gtk_box_pack_start(reinterpret_cast<GtkBox*>(r_mem), w.expram_spin, 0, 0, 0);
    gtk_box_pack_start(reinterpret_cast<GtkBox*>(r_mem), w.arena_check, 0, 0, 0);
    add_grid_row(g4, 2, "VRAM & ExpertCache:", r_mem);

    add_grid_row(g4, 3, "Route Profile Path:", make_entry_with_browse(w.route_entry, g_app.adv.route_profile));

    GtkWidget* r_net = gtk_box_new(GTK_ORIENTATION_HORIZONTAL, 6);
    w.host_entry   = gtk_entry_new();
    w.port_spin    = gtk_spin_button_new_with_range(1024, 65535, 1);
    w.apikey_entry = gtk_entry_new();
    gtk_entry_set_visibility(reinterpret_cast<GtkEntry*>(w.apikey_entry), 0);
    gtk_entry_set_placeholder_text(reinterpret_cast<GtkEntry*>(w.apikey_entry), "Optional API Key");
    gtk_box_pack_start(reinterpret_cast<GtkBox*>(r_net), gtk_label_new("Host:"), 0, 0, 0);
    gtk_box_pack_start(reinterpret_cast<GtkBox*>(r_net), w.host_entry, 0, 0, 0);
    gtk_box_pack_start(reinterpret_cast<GtkBox*>(r_net), gtk_label_new("Port:"), 0, 0, 0);
    gtk_box_pack_start(reinterpret_cast<GtkBox*>(r_net), w.port_spin, 0, 0, 0);
    gtk_box_pack_start(reinterpret_cast<GtkBox*>(r_net), gtk_label_new("Key:"), 0, 0, 0);
    gtk_box_pack_start(reinterpret_cast<GtkBox*>(r_net), w.apikey_entry, 1, 1, 0);
    add_grid_row(g4, 4, "Server Endpoint:", r_net);

    gtk_container_add(reinterpret_cast<GtkContainer*>(f4), g4);
    gtk_box_pack_start(reinterpret_cast<GtkBox*>(outer), f4, 0, 1, 0);

    // Action Buttons Bar
    GtkWidget* act = gtk_box_new(GTK_ORIENTATION_HORIZONTAL, 8);
    GtkWidget* save_btn  = gtk_button_new_with_label("💾 Save Custom Profile");
    GtkWidget* apply_btn = gtk_button_new_with_label("⚡ Apply & Restart Server");
    GtkWidget* reset_btn = gtk_button_new_with_label("↺ Reset Defaults");
    gtk_style_context_add_class(gtk_widget_get_style_context(apply_btn), "primary-btn");
    g_signal_connect_data(save_btn, "clicked", reinterpret_cast<void*>(on_save_custom_profile), nullptr, nullptr, 0);
    g_signal_connect_data(apply_btn, "clicked", reinterpret_cast<void*>(on_apply_custom_profile), nullptr, nullptr, 0);
    g_signal_connect_data(reset_btn, "clicked", reinterpret_cast<void*>(on_reset_defaults), nullptr, nullptr, 0);
    gtk_box_pack_start(reinterpret_cast<GtkBox*>(act), save_btn, 0, 0, 0);
    gtk_box_pack_start(reinterpret_cast<GtkBox*>(act), apply_btn, 1, 1, 0);
    gtk_box_pack_start(reinterpret_cast<GtkBox*>(act), reset_btn, 0, 0, 0);
    gtk_box_pack_start(reinterpret_cast<GtkBox*>(outer), act, 0, 1, 0);

    return sc;
}

// -----------------------------------------------------------------------------
// Headless Self-Test
// -----------------------------------------------------------------------------
static int run_self_test(bool live) {
    int passed = 0, failed = 0;
    auto check = [&](const char* label, bool ok, const std::string& detail = "") {
        if (ok) { ++passed; std::printf("[PASS] %s%s%s\n", label, detail.empty() ? "" : " — ", detail.c_str()); }
        else    { ++failed; std::printf("[FAIL] %s (%s)\n", label, detail.c_str()); }
    };

    {
        StreamResult sr;
        std::string c, r;
        bool ok1 = parse_sse_line(R"({"choices":[{"delta":{"reasoning_content":"Think."}}]})", sr, c, r);
        std::string r1 = r;
        bool ok2 = parse_sse_line(
            R"({"choices":[{"delta":{"content":"42","tool_calls":[{"id":"call_1","type":"function","function":{"name":"get_gpu_temp","arguments":"{\"gpu\":0}"}}]}}],"usage":{"completion_tokens":18,"reasoning_tokens":7},"timings":{"predicted_per_second":142.5,"prompt_per_second":920.0,"dspark_acc":0.76,"dspark_tok_per_rd":4.3,"prefix_reused":256,"suffix_accepted":12,"think_loop_bursts":1,"long_loop_closed":false}})",
            sr, c, r);
        check("SSE reasoning + content + tool_calls + v1.3 timings parse",
              ok1 && ok2 && r1 == "Think." && c == "42" && sr.tg_tps > 142.0 &&
              sr.dspark_acc > 0.75 && sr.dspark_tok_per_rd > 4.2 && sr.reasoning_tokens == 7 &&
              sr.prefix_reused == 256 && sr.suffix_accepted == 12 && sr.think_loop_bursts == 1 &&
              sr.tool_calls.size() == 1 && sr.tool_calls[0].first == "get_gpu_temp");
    }
    {
        check("Inkling-2 7-level effort_map & 13-preset GP104/GP102 table",
              kNumEfforts == 7 && std::strcmp(kEfforts[0].key, "none") == 0 &&
              std::strcmp(kEfforts[6].key, "max") == 0 && kNumPresets == 13);
    }
    {
        AdvancedSettings p6000;
        p6000.model_size_gib = 19.62; p6000.ncard = 2; p6000.card_vram_mib = 24576; p6000.max_ctx = 262144; p6000.kv8 = false;
        VramFitResult f1 = compute_vram_fit(p6000);

        AdvancedSettings g1080ti;
        g1080ti.model_size_gib = 14.98; g1080ti.ncard = 2; g1080ti.card_vram_mib = 11264; g1080ti.max_ctx = 65536; g1080ti.kv8 = true;
        VramFitResult f2 = compute_vram_fit(g1080ti);

        AdvancedSettings gp104_2x;
        gp104_2x.model_size_gib = 14.51; gp104_2x.ncard = 2; gp104_2x.card_vram_mib = 8192; gp104_2x.max_ctx = 32768; gp104_2x.kv8 = true; gp104_2x.expert_ram_gib = 2.5;
        VramFitResult f3 = compute_vram_fit(gp104_2x);

        check("VRAM Fit Meter (2xP6000 / 2x1080Ti / 2x8GB GP104)",
              f1.fits && f2.fits && f3.fits && f1.total_used_mib < 15500 && f2.total_used_mib < 9500 && f3.total_used_mib < 7200,
              "2xP6000=" + std::to_string(f1.total_used_mib) + "M, 2x1080Ti=" + std::to_string(f2.total_used_mib) +
              "M, 2x8G=" + std::to_string(f3.total_used_mib) + "M");
    }
    {
        std::vector<GpuReading> gtx2 = {{0,"GeForce GTX 1080 Ti",0,11264,40,20,"580.95"},{1,"GeForce GTX 1080 Ti",0,11264,40,20,"580.95"}};
        auto d_bad = classify_pascal_driver(gtx2, "595.10", false, "12.8");
        auto d_warn = classify_pascal_driver(gtx2, "580.95", false, "12.8");
        auto d_nv = classify_pascal_driver(gtx2, "580.95", true, "12.8");
        std::vector<GpuReading> q2 = {{0,"Quadro P6000",0,24576,40,20,"580.196.07"},{1,"Quadro P6000",0,24576,40,20,"580.196.07"}};
        auto d_q = classify_pascal_driver(q2, "580.196.07", false, "12.8");
        check("Pascal driver audit (590+ error / GTX 580 warn / nvdriver ok / Quadro 580 ok)",
              d_bad.status == "error" && d_warn.status == "warn" && d_nv.status == "ok" && d_q.status == "ok");
    }
    {
        AdvancedSettings src;
        src.kv8 = true; src.max_ctx = 65536; src.ncard = 4; src.ring_f32 = true; src.ans_temp = 0.15; src.port = 8098;
        std::string js = serialize_custom_profile_json(src);
        AdvancedSettings dst;
        bool ok = parse_custom_profile_json(js, dst);
        check("Advanced Settings JSON round-trip",
              ok && dst.kv8 == true && dst.max_ctx == 65536 && dst.ncard == 4 && dst.ring_f32 == true &&
              std::fabs(dst.ans_temp - 0.15) < 1e-3 && dst.port == 8098);
    }
    {
        auto gpus = read_gpu_readings();
        auto da = run_live_driver_audit(gpus);
        check("Live nvidia-smi & Pascal driver probe", !da.badge.empty(), da.badge);
    }
    {
        BusEnvelope env;
        bool ok = parse_bus_line(
            R"({"seq":12,"ts":"2026-12-14 04:20:00","from":"inkling-studio","to":"antigravity","kind":"chat","thread_id":"t1","body":"Ready"})",
            env);
        check("Agent Bus JSONL parser", ok && env.seq == 12 && env.from == "inkling-studio" && env.body == "Ready");
    }

    if (live) {
        HealthInfo hi = probe_server_health(g_app.cfg.host, g_app.cfg.port);
        check("live /health probe", hi.ready, g_app.cfg.host + ":" + std::to_string(g_app.cfg.port));
    }

    std::printf("inkling-studio self-test: %d passed, %d failed\n", passed, failed);
    return (failed == 0) ? 0 : 1;
}

static void print_usage(const char* argv0) {
    std::printf(
        "Usage: %s [options]\n"
        "  --host HOST       Inkling server host (default 127.0.0.1)\n"
        "  --port PORT       Inkling server port (default 8098)\n"
        "  --model ID        Model name or 'auto' (default auto)\n"
        "  --api-key KEY     Optional Bearer API key\n"
        "  --title TITLE     Window title\n"
        "  --ctl PATH        Path to serve/inkling_ctl.sh\n"
        "  --bus-file PATH   Override z420_agent_bus/bus.jsonl path\n"
        "  --pin             Pin window always-on-top at startup\n"
        "  --light           Start in high-contrast Light mode (default: Dark)\n"
        "  --tab N           Initial tab index (0=Chat, 1=Advanced, 2=System, 3=Guide)\n"
        "  --self-test       Run offline self-tests\n"
        "  --self-test-live  Run live /health self-test against --host:--port\n",
        argv0);
}

int main(int argc, char** argv) {
    signal(SIGPIPE, SIG_IGN);
    bool do_self_test = false;
    bool do_live_test = false;

    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "-h") == 0 || std::strcmp(argv[i], "--help") == 0) {
            print_usage(argv[0]); return 0;
        } else if (std::strcmp(argv[i], "--self-test") == 0) {
            do_self_test = true;
        } else if (std::strcmp(argv[i], "--self-test-live") == 0) {
            do_live_test = true;
        } else if (std::strcmp(argv[i], "--pin") == 0) {
            g_app.cfg.start_pinned = true;
        } else if (std::strcmp(argv[i], "--no-pin") == 0) {
            g_app.cfg.start_pinned = false;
        } else if (std::strcmp(argv[i], "--host") == 0 && i + 1 < argc) {
            g_app.cfg.host = argv[++i];
        } else if (std::strcmp(argv[i], "--port") == 0 && i + 1 < argc) {
            g_app.cfg.port = std::atoi(argv[++i]);
        } else if (std::strcmp(argv[i], "--model") == 0 && i + 1 < argc) {
            g_app.cfg.model = argv[++i];
        } else if (std::strcmp(argv[i], "--api-key") == 0 && i + 1 < argc) {
            g_app.cfg.api_key = argv[++i];
        } else if (std::strcmp(argv[i], "--title") == 0 && i + 1 < argc) {
            g_app.cfg.title = argv[++i];
        } else if (std::strcmp(argv[i], "--ctl") == 0 && i + 1 < argc) {
            g_app.cfg.ctl_script = argv[++i];
        } else if (std::strcmp(argv[i], "--bus-file") == 0 && i + 1 < argc) {
            g_app.cfg.bus_file = argv[++i];
        } else if (std::strcmp(argv[i], "--light") == 0) {
            g_app.dark_theme = false;
        } else if (std::strcmp(argv[i], "--tab") == 0 && i + 1 < argc) {
            g_app.initial_tab = std::atoi(argv[++i]);
        }
    }
    if (do_self_test) return run_self_test(false);
    if (do_live_test) return run_self_test(true);

    // Load saved custom profile if present
    {
        std::ifstream pin(custom_profile_path());
        if (pin.good()) {
            std::ostringstream ss; ss << pin.rdbuf();
            parse_custom_profile_json(ss.str(), g_app.adv);
        }
        g_app.adv.host = g_app.cfg.host;
        g_app.adv.port = g_app.cfg.port;
        g_app.adv.api_key = g_app.cfg.api_key;
    }

    g_set_prgname("inkling-studio");
    g_set_application_name("Inkling 2 Pascal Studio");
    gtk_init(&argc, &argv);

    g_app.css_provider = gtk_css_provider_new();
    apply_theme_css();
    gtk_style_context_add_provider_for_screen(
        gdk_screen_get_default(), reinterpret_cast<GtkStyleProvider*>(g_app.css_provider),
        GTK_STYLE_PROVIDER_PRIORITY_USER);

    g_app.pinned = g_app.cfg.start_pinned;
    g_app.window = gtk_window_new(GTK_WINDOW_TOPLEVEL);
    gtk_window_set_title(reinterpret_cast<GtkWindow*>(g_app.window), g_app.cfg.title.c_str());
    gtk_window_set_default_size(reinterpret_cast<GtkWindow*>(g_app.window), 920, 820);
    gtk_window_set_role(reinterpret_cast<GtkWindow*>(g_app.window), "inkling-studio");
    if (g_app.pinned) {
        gtk_window_set_keep_above(reinterpret_cast<GtkWindow*>(g_app.window), 1);
        gtk_window_stick(reinterpret_cast<GtkWindow*>(g_app.window));
    }
    gtk_style_context_add_class(gtk_widget_get_style_context(g_app.window),
                                g_app.dark_theme ? "studio-dark" : "studio-light");
    g_signal_connect_data(g_app.window, "destroy", reinterpret_cast<void*>(gtk_main_quit), nullptr, nullptr, 0);

    GtkWidget* root = gtk_box_new(GTK_ORIENTATION_VERTICAL, 0);
    gtk_container_add(reinterpret_cast<GtkContainer*>(g_app.window), root);

    // 1) Top Control Strip
    GtkWidget* top = gtk_box_new(GTK_ORIENTATION_HORIZONTAL, 6);
    gtk_style_context_add_class(gtk_widget_get_style_context(top), "header-strip");
    g_app.effort_combo = gtk_combo_box_text_new();
    for (int i = 0; i < kNumEfforts; ++i) {
        gtk_combo_box_text_append(reinterpret_cast<GtkComboBoxText*>(g_app.effort_combo), kEfforts[i].key, kEfforts[i].label);
    }
    gtk_combo_box_set_active(reinterpret_cast<GtkComboBox*>(g_app.effort_combo), 3); // medium (0.7)
    g_app.show_think_check = gtk_check_button_new_with_label("🧠 Show Think");
    gtk_toggle_button_set_active(reinterpret_cast<GtkToggleButton*>(g_app.show_think_check), 1);
    g_app.sidecar_btn = gtk_button_new_with_label("📡 Sidecar");
    g_signal_connect_data(g_app.sidecar_btn, "clicked", reinterpret_cast<void*>(on_toggle_sidecar), nullptr, nullptr, 0);
    g_app.popout_btn = gtk_button_new_with_label("🪟 Pop Out");
    g_signal_connect_data(g_app.popout_btn, "clicked", reinterpret_cast<void*>(on_popout_clicked), nullptr, nullptr, 0);
    g_app.pin_btn = gtk_button_new_with_label(g_app.pinned ? "📌 Pinned" : "📌 Pin");
    g_signal_connect_data(g_app.pin_btn, "clicked", reinterpret_cast<void*>(on_pin_clicked), nullptr, nullptr, 0);
    g_app.theme_btn = gtk_button_new_with_label(g_app.dark_theme ? "☀️ Light" : "🌙 Dark");
    g_signal_connect_data(g_app.theme_btn, "clicked", reinterpret_cast<void*>(on_theme_clicked), nullptr, nullptr, 0);
    GtkWidget* dossier_btn = gtk_button_new_with_label("📋 Dossier");
    g_signal_connect_data(dossier_btn, "clicked", reinterpret_cast<void*>(on_open_dossier), nullptr, nullptr, 0);

    gtk_box_pack_start(reinterpret_cast<GtkBox*>(top), g_app.effort_combo, 0, 0, 0);
    gtk_box_pack_start(reinterpret_cast<GtkBox*>(top), g_app.show_think_check, 0, 0, 0);
    gtk_box_pack_end(reinterpret_cast<GtkBox*>(top), g_app.theme_btn, 0, 0, 0);
    gtk_box_pack_end(reinterpret_cast<GtkBox*>(top), dossier_btn, 0, 0, 0);
    gtk_box_pack_end(reinterpret_cast<GtkBox*>(top), g_app.pin_btn, 0, 0, 0);
    gtk_box_pack_end(reinterpret_cast<GtkBox*>(top), g_app.popout_btn, 0, 0, 0);
    gtk_box_pack_end(reinterpret_cast<GtkBox*>(top), g_app.sidecar_btn, 0, 0, 0);
    gtk_box_pack_start(reinterpret_cast<GtkBox*>(root), top, 0, 1, 0);

    // 2) Mode Bar (All 9 GP104/GP102 Presets + Apply + Stop Server)
    GtkWidget* mrow = gtk_box_new(GTK_ORIENTATION_HORIZONTAL, 6);
    gtk_style_context_add_class(gtk_widget_get_style_context(mrow), "mode-strip");
    g_app.mode_combo = gtk_combo_box_text_new();
    for (int i = 0; i < kNumPresets; ++i) {
        gtk_combo_box_text_append(reinterpret_cast<GtkComboBoxText*>(g_app.mode_combo), kPresets[i].id, kPresets[i].label);
    }
    gtk_combo_box_set_active(reinterpret_cast<GtkComboBox*>(g_app.mode_combo), 0);
    g_app.apply_mode_btn = gtk_button_new_with_label("⚡ Apply");
    g_app.stop_srv_btn   = gtk_button_new_with_label("⏹ Stop Server");
    gtk_style_context_add_class(gtk_widget_get_style_context(g_app.apply_mode_btn), "primary-btn");
    gtk_style_context_add_class(gtk_widget_get_style_context(g_app.stop_srv_btn), "danger-btn");
    g_signal_connect_data(g_app.apply_mode_btn, "clicked", reinterpret_cast<void*>(on_apply_mode), nullptr, nullptr, 0);
    g_signal_connect_data(g_app.stop_srv_btn, "clicked", reinterpret_cast<void*>(on_stop_server), nullptr, nullptr, 0);
    g_app.resolved_ctl = resolve_ctl_script(g_app.cfg);
    if (g_app.resolved_ctl.empty()) {
        gtk_widget_set_sensitive(g_app.apply_mode_btn, 0);
        gtk_widget_set_sensitive(g_app.stop_srv_btn, 0);
    }
    gtk_box_pack_start(reinterpret_cast<GtkBox*>(mrow), gtk_label_new("Mode:"), 0, 0, 0);
    gtk_box_pack_start(reinterpret_cast<GtkBox*>(mrow), g_app.mode_combo, 1, 1, 0);
    gtk_box_pack_start(reinterpret_cast<GtkBox*>(mrow), g_app.apply_mode_btn, 0, 0, 0);
    gtk_box_pack_start(reinterpret_cast<GtkBox*>(mrow), g_app.stop_srv_btn, 0, 0, 0);
    gtk_box_pack_start(reinterpret_cast<GtkBox*>(root), mrow, 0, 1, 0);

    // 3) Ornith-style Live Hardware Telemetry Strip
    GtkWidget* tstrip = gtk_box_new(GTK_ORIENTATION_HORIZONTAL, 8);
    gtk_style_context_add_class(gtk_widget_get_style_context(tstrip), "telemetry-strip");

    auto make_gpu_chip = [&](GtkWidget*& lbl_out, GtkWidget*& bar_out) {
        GtkWidget* box = gtk_box_new(GTK_ORIENTATION_VERTICAL, 2);
        gtk_style_context_add_class(gtk_widget_get_style_context(box), "telemetry-chip");
        lbl_out = gtk_label_new("GPU: probing...");
        gtk_label_set_xalign(reinterpret_cast<GtkLabel*>(lbl_out), 0.0f);
        bar_out = gtk_progress_bar_new();
        gtk_widget_set_size_request(bar_out, 160, 8);
        gtk_box_pack_start(reinterpret_cast<GtkBox*>(box), lbl_out, 0, 1, 0);
        gtk_box_pack_start(reinterpret_cast<GtkBox*>(box), bar_out, 0, 1, 0);
        return box;
    };
    gtk_box_pack_start(reinterpret_cast<GtkBox*>(tstrip), make_gpu_chip(g_app.gpu0_lbl, g_app.gpu0_bar), 1, 1, 0);
    g_app.gpu1_box = make_gpu_chip(g_app.gpu1_lbl, g_app.gpu1_bar);
    gtk_box_pack_start(reinterpret_cast<GtkBox*>(tstrip), g_app.gpu1_box, 1, 1, 0);

    GtkWidget* meta_chip = gtk_box_new(GTK_ORIENTATION_VERTICAL, 2);
    gtk_style_context_add_class(gtk_widget_get_style_context(meta_chip), "telemetry-chip");
    g_app.drv_badge_lbl = gtk_label_new("Driver: checking...");
    g_app.speed_lbl     = gtk_label_new("⚡ – tok/s · PP –");
    g_app.dspark_lbl    = gtk_label_new("DSpark: –");
    gtk_label_set_xalign(reinterpret_cast<GtkLabel*>(g_app.drv_badge_lbl), 0.0f);
    gtk_label_set_xalign(reinterpret_cast<GtkLabel*>(g_app.speed_lbl), 0.0f);
    gtk_label_set_xalign(reinterpret_cast<GtkLabel*>(g_app.dspark_lbl), 0.0f);
    gtk_box_pack_start(reinterpret_cast<GtkBox*>(meta_chip), g_app.drv_badge_lbl, 0, 1, 0);
    gtk_box_pack_start(reinterpret_cast<GtkBox*>(meta_chip), g_app.speed_lbl, 0, 1, 0);
    gtk_box_pack_start(reinterpret_cast<GtkBox*>(meta_chip), g_app.dspark_lbl, 0, 1, 0);
    gtk_box_pack_start(reinterpret_cast<GtkBox*>(tstrip), meta_chip, 1, 1, 0);
    gtk_box_pack_start(reinterpret_cast<GtkBox*>(root), tstrip, 0, 1, 0);

    // 4) Main Paned: 4-Tab Notebook + Toggleable Agent Bus Sidecar
    g_app.main_paned = gtk_paned_new(GTK_ORIENTATION_HORIZONTAL);
    gtk_box_pack_start(reinterpret_cast<GtkBox*>(root), g_app.main_paned, 1, 1, 0);

    GtkWidget* nb = gtk_notebook_new();
    g_app.notebook = nb;
    gtk_widget_set_size_request(nb, 640, -1);
    gtk_paned_pack1(reinterpret_cast<GtkPaned*>(g_app.main_paned), nb, 1, 0);
    gtk_paned_pack2(reinterpret_cast<GtkPaned*>(g_app.main_paned), build_bus_box(g_app.sidecar, false), 1, 0);

    // Tab 1: 💬 Chat
    GtkWidget* chat_tab = gtk_box_new(GTK_ORIENTATION_VERTICAL, 4);
    gtk_container_set_border_width(reinterpret_cast<GtkContainer*>(chat_tab), 6);

    GtkWidget* chips = gtk_box_new(GTK_ORIENTATION_HORIZONTAL, 4);
    struct QuickChip { const char* lbl; const char* txt; };
    static const QuickChip kChips[] = {
        {"⚡ C++17 Ring", "Write a fast C++17 lock-free SPSC ring buffer with unit tests."},
        {"🔬 Pascal sm_61", "Explain Pascal sm_61 __dp4a quantization and why Q4_K/Q4_1/Q8_0 outperform FP16."},
        {"🧮 Math Reason", "How many 4-digit integers have strictly increasing digits? Show steps."},
        {"🔍 Bug Audit", "Carefully audit the following code for bugs, races, and edge cases:\n\n"},
    };
    for (const auto& qc : kChips) {
        GtkWidget* b = gtk_button_new_with_label(qc.lbl);
        g_signal_connect_data(b, "clicked", reinterpret_cast<void*>(on_quick_chip), const_cast<char*>(qc.txt), nullptr, 0);
        gtk_box_pack_start(reinterpret_cast<GtkBox*>(chips), b, 0, 0, 0);
    }
    gtk_box_pack_start(reinterpret_cast<GtkBox*>(chat_tab), chips, 0, 1, 0);

    GtkWidget* chat_sc = gtk_scrolled_window_new(nullptr, nullptr);
    gtk_style_context_add_class(gtk_widget_get_style_context(chat_sc), "chat-frame");
    gtk_scrolled_window_set_policy(reinterpret_cast<GtkScrolledWindow*>(chat_sc), GTK_POLICY_NEVER, GTK_POLICY_AUTOMATIC);
    g_app.chat_view = gtk_text_view_new();
    gtk_text_view_set_editable(reinterpret_cast<GtkTextView*>(g_app.chat_view), 0);
    gtk_text_view_set_cursor_visible(reinterpret_cast<GtkTextView*>(g_app.chat_view), 0);
    gtk_text_view_set_wrap_mode(reinterpret_cast<GtkTextView*>(g_app.chat_view), GTK_WRAP_WORD_CHAR);
    gtk_text_view_set_left_margin(reinterpret_cast<GtkTextView*>(g_app.chat_view), 8);
    gtk_text_view_set_right_margin(reinterpret_cast<GtkTextView*>(g_app.chat_view), 8);
    g_app.chat_buf = gtk_text_view_get_buffer(reinterpret_cast<GtkTextView*>(g_app.chat_view));
    GtkTextIter eit;
    gtk_text_buffer_get_end_iter(g_app.chat_buf, &eit);
    g_app.end_mark = gtk_text_buffer_create_mark(g_app.chat_buf, "end", &eit, 0);
    gtk_container_add(reinterpret_cast<GtkContainer*>(chat_sc), g_app.chat_view);
    gtk_box_pack_start(reinterpret_cast<GtkBox*>(chat_tab), chat_sc, 1, 1, 0);

    GtkWidget* in_sc = gtk_scrolled_window_new(nullptr, nullptr);
    gtk_style_context_add_class(gtk_widget_get_style_context(in_sc), "input-frame");
    gtk_scrolled_window_set_policy(reinterpret_cast<GtkScrolledWindow*>(in_sc), GTK_POLICY_NEVER, GTK_POLICY_AUTOMATIC);
    gtk_widget_set_size_request(in_sc, -1, 68);
    g_app.input_view = gtk_text_view_new();
    gtk_text_view_set_wrap_mode(reinterpret_cast<GtkTextView*>(g_app.input_view), GTK_WRAP_WORD_CHAR);
    g_app.input_buf = gtk_text_view_get_buffer(reinterpret_cast<GtkTextView*>(g_app.input_view));
    g_signal_connect_data(g_app.input_view, "key-press-event", reinterpret_cast<void*>(on_input_key), nullptr, nullptr, 0);
    gtk_container_add(reinterpret_cast<GtkContainer*>(in_sc), g_app.input_view);
    gtk_box_pack_start(reinterpret_cast<GtkBox*>(chat_tab), in_sc, 0, 1, 0);

    GtkWidget* brow = gtk_box_new(GTK_ORIENTATION_HORIZONTAL, 4);
    g_app.send_btn = gtk_button_new_with_label("🚀 Send");
    g_app.stop_btn = gtk_button_new_with_label("⏹ Stop");
    gtk_style_context_add_class(gtk_widget_get_style_context(g_app.send_btn), "primary-btn");
    gtk_style_context_add_class(gtk_widget_get_style_context(g_app.stop_btn), "danger-btn");
    GtkWidget* copy_btn  = gtk_button_new_with_label("📋 Copy");
    GtkWidget* clear_btn = gtk_button_new_with_label("🧹 Clear");
    gtk_widget_set_sensitive(g_app.stop_btn, 0);
    g_signal_connect_data(g_app.send_btn, "clicked", reinterpret_cast<void*>(on_send_clicked), nullptr, nullptr, 0);
    g_signal_connect_data(g_app.stop_btn, "clicked", reinterpret_cast<void*>(on_stop_gen), nullptr, nullptr, 0);
    g_signal_connect_data(copy_btn, "clicked", reinterpret_cast<void*>(on_copy_last), nullptr, nullptr, 0);
    g_signal_connect_data(clear_btn, "clicked", reinterpret_cast<void*>(on_clear_chat), nullptr, nullptr, 0);
    gtk_box_pack_start(reinterpret_cast<GtkBox*>(brow), g_app.send_btn, 1, 1, 0);
    gtk_box_pack_start(reinterpret_cast<GtkBox*>(brow), g_app.stop_btn, 0, 0, 0);
    gtk_box_pack_start(reinterpret_cast<GtkBox*>(brow), copy_btn, 0, 0, 0);
    gtk_box_pack_start(reinterpret_cast<GtkBox*>(brow), clear_btn, 0, 0, 0);
    gtk_box_pack_start(reinterpret_cast<GtkBox*>(chat_tab), brow, 0, 1, 0);
    gtk_notebook_append_page(reinterpret_cast<GtkNotebook*>(nb), chat_tab, gtk_label_new("💬 Chat"));

    // Tab 2: ⚙️ Advanced Settings
    gtk_notebook_append_page(reinterpret_cast<GtkNotebook*>(nb), build_advanced_settings_tab(), gtk_label_new("⚙️ Advanced Settings"));
    apply_adv_to_ui(g_app.adv);

    // Tab 3: 📝 System Prompt
    GtkWidget* sys_tab = gtk_box_new(GTK_ORIENTATION_VERTICAL, 6);
    gtk_container_set_border_width(reinterpret_cast<GtkContainer*>(sys_tab), 8);
    GtkWidget* sp_row = gtk_box_new(GTK_ORIENTATION_HORIZONTAL, 4);
    static const QuickChip kSysPresets[] = {
        {"Default Engineering", kDefaultSysPrompt},
        {"Pascal CUDA Expert", "You are a senior NVIDIA Pascal sm_61 CUDA & C++17 systems engineer. Provide exact, verified code."},
        {"Strict JSON", "Return valid RFC-8259 JSON only without markdown fences."},
        {"Deep Math", "Solve step-by-step and double-check all arithmetic before concluding."},
    };
    for (const auto& sp : kSysPresets) {
        GtkWidget* b = gtk_button_new_with_label(sp.lbl);
        g_signal_connect_data(b, "clicked", reinterpret_cast<void*>(on_sys_preset), const_cast<char*>(sp.txt), nullptr, 0);
        gtk_box_pack_start(reinterpret_cast<GtkBox*>(sp_row), b, 0, 0, 0);
    }
    gtk_box_pack_start(reinterpret_cast<GtkBox*>(sys_tab), sp_row, 0, 1, 0);
    GtkWidget* sys_sc = gtk_scrolled_window_new(nullptr, nullptr);
    gtk_scrolled_window_set_policy(reinterpret_cast<GtkScrolledWindow*>(sys_sc), GTK_POLICY_AUTOMATIC, GTK_POLICY_AUTOMATIC);
    g_app.sys_view = gtk_text_view_new();
    gtk_text_view_set_wrap_mode(reinterpret_cast<GtkTextView*>(g_app.sys_view), GTK_WRAP_WORD_CHAR);
    gtk_style_context_add_class(gtk_widget_get_style_context(g_app.sys_view), "mono-view");
    g_app.sys_buf = gtk_text_view_get_buffer(reinterpret_cast<GtkTextView*>(g_app.sys_view));
    std::string sp_txt = load_system_prompt();
    gtk_text_buffer_set_text(g_app.sys_buf, sp_txt.c_str(), -1);
    gtk_container_add(reinterpret_cast<GtkContainer*>(sys_sc), g_app.sys_view);
    gtk_box_pack_start(reinterpret_cast<GtkBox*>(sys_tab), sys_sc, 1, 1, 0);
    GtkWidget* save_sys = gtk_button_new_with_label("💾 Save System Prompt");
    g_signal_connect_data(save_sys, "clicked", reinterpret_cast<void*>(on_save_sys), nullptr, nullptr, 0);
    gtk_box_pack_start(reinterpret_cast<GtkBox*>(sys_tab), save_sys, 0, 1, 0);
    gtk_notebook_append_page(reinterpret_cast<GtkNotebook*>(nb), sys_tab, gtk_label_new("📝 System Prompt"));

    // Tab 4: 📖 Guide & Driver Check
    GtkWidget* gtab = gtk_box_new(GTK_ORIENTATION_VERTICAL, 6);
    gtk_container_set_border_width(reinterpret_cast<GtkContainer*>(gtab), 8);
    GtkWidget* dbox = gtk_box_new(GTK_ORIENTATION_VERTICAL, 4);
    gtk_style_context_add_class(gtk_widget_get_style_context(dbox), "driver-warn-box");
    g_app.driver_live_lbl = gtk_label_new("Running live Pascal (sm_61) driver audit...");
    gtk_label_set_xalign(reinterpret_cast<GtkLabel*>(g_app.driver_live_lbl), 0.0f);
    GtkWidget* dbtns = gtk_box_new(GTK_ORIENTATION_HORIZONTAL, 6);
    GtkWidget* recheck_btn = gtk_button_new_with_label("🔄 Re-run Driver Check");
    GtkWidget* browser_btn = gtk_button_new_with_label("🌐 Open Browser Studio");
    GtkWidget* guide_dossier_btn = gtk_button_new_with_label("📋 Open HTML Dossier");
    g_signal_connect_data(recheck_btn, "clicked", reinterpret_cast<void*>(refresh_driver_check_ui), nullptr, nullptr, 0);
    g_signal_connect_data(browser_btn, "clicked", reinterpret_cast<void*>(on_open_browser), nullptr, nullptr, 0);
    g_signal_connect_data(guide_dossier_btn, "clicked", reinterpret_cast<void*>(on_open_dossier), nullptr, nullptr, 0);
    gtk_box_pack_start(reinterpret_cast<GtkBox*>(dbtns), recheck_btn, 0, 0, 0);
    gtk_box_pack_start(reinterpret_cast<GtkBox*>(dbtns), browser_btn, 0, 0, 0);
    gtk_box_pack_start(reinterpret_cast<GtkBox*>(dbtns), guide_dossier_btn, 0, 0, 0);
    gtk_box_pack_start(reinterpret_cast<GtkBox*>(dbox), g_app.driver_live_lbl, 0, 1, 0);
    gtk_box_pack_start(reinterpret_cast<GtkBox*>(dbox), dbtns, 0, 1, 0);
    gtk_box_pack_start(reinterpret_cast<GtkBox*>(gtab), dbox, 0, 1, 0);

    GtkWidget* gsc = gtk_scrolled_window_new(nullptr, nullptr);
    gtk_scrolled_window_set_policy(reinterpret_cast<GtkScrolledWindow*>(gsc), GTK_POLICY_AUTOMATIC, GTK_POLICY_AUTOMATIC);
    GtkWidget* gv = gtk_text_view_new();
    gtk_text_view_set_editable(reinterpret_cast<GtkTextView*>(gv), 0);
    gtk_text_view_set_cursor_visible(reinterpret_cast<GtkTextView*>(gv), 0);
    gtk_text_view_set_wrap_mode(reinterpret_cast<GtkTextView*>(gv), GTK_WRAP_WORD_CHAR);
    gtk_style_context_add_class(gtk_widget_get_style_context(gv), "mono-view");
    gtk_text_buffer_set_text(gtk_text_view_get_buffer(reinterpret_cast<GtkTextView*>(gv)), kPascalGuideText, -1);
    gtk_container_add(reinterpret_cast<GtkContainer*>(gsc), gv);
    gtk_box_pack_start(reinterpret_cast<GtkBox*>(gtab), gsc, 1, 1, 0);
    gtk_notebook_append_page(reinterpret_cast<GtkNotebook*>(nb), gtab, gtk_label_new("📖 Guide & Driver Check"));

    // Footer Status Bar
    GtkWidget* sbox = gtk_box_new(GTK_ORIENTATION_HORIZONTAL, 0);
    gtk_style_context_add_class(gtk_widget_get_style_context(sbox), "status-strip");
    g_app.status_label = gtk_label_new("Connecting to Inkling 2 Pascal server...");
    gtk_label_set_xalign(reinterpret_cast<GtkLabel*>(g_app.status_label), 0.0f);
    gtk_box_pack_start(reinterpret_cast<GtkBox*>(sbox), g_app.status_label, 1, 1, 0);
    gtk_box_pack_end(reinterpret_cast<GtkBox*>(root), sbox, 0, 1, 0);

    // Restore chat history
    auto past = load_recent_history(12);
    {
        std::lock_guard<std::mutex> lk(g_app.mu);
        g_app.history = past;
        for (auto it = past.rbegin(); it != past.rend(); ++it) {
            if (it->role == "assistant") { g_app.last_reply = it->content; break; }
        }
    }
    append_chat_markup(
        "<b>⚡ Inkling 2 Pascal Studio — Pure Pascal sm_61 (GP104 &amp; GP102)</b>\n"
        "<span size=\"small\">Endpoint: <tt>http://" + g_app.cfg.host + ":" + std::to_string(g_app.cfg.port) +
        "</tt> · Browser Studio live at the same URL.</span>\n\n");
    for (const auto& m : past) {
        char* esc = g_markup_escape_text(m.content.c_str(), -1);
        append_chat_markup(std::string(m.role == "user" ? "<b>You:</b> " : "<b>Inkling-2:</b> ") + esc + "\n\n");
        g_free(esc);
    }

    gtk_widget_show_all(g_app.window);
    if (g_app.sidecar.root_box) gtk_widget_hide(g_app.sidecar.root_box);
    if (g_app.initial_tab > 0 && g_app.initial_tab < 4 && g_app.notebook) {
        gtk_notebook_set_current_page(reinterpret_cast<GtkNotebook*>(g_app.notebook), g_app.initial_tab);
    }
    gtk_widget_grab_focus(g_app.input_view);

    refresh_driver_check_ui();
    on_telemetry_tick(nullptr);
    g_timeout_add(2500, on_telemetry_tick, nullptr);
    g_timeout_add(1000, on_bus_tick, nullptr);
    gtk_main();
    return 0;
}
