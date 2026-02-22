import cv2
import numpy as np
import tkinter as tk
from tkinter import filedialog, Label, Button, Entry, StringVar, messagebox
from skimage.metrics import structural_similarity as ssim
import os

# Global variables
mode = "Accuracy"
perfect_image = None
imperfect_images = []
search_image = None
standard_size = (512, 512)

def select_mode():
    global mode
    mode = mode_var.get()
    if mode == "Speed" or mode == "Search":
        threshold_label.pack()
        threshold_entry.pack()
        select_perfect_button.pack() if mode == "Speed" else select_search_button.pack()
    else:
        threshold_label.pack_forget()
        threshold_entry.pack_forget()
        select_perfect_button.pack_forget()
        select_search_button.pack_forget()
    result_label.config(text="Difference: Not calculated yet")
    view_button.pack_forget()

def compare_images():
    global imperfect_images, perfect_image, search_image

    if mode == "Accuracy":
        root.destroy()  # Close Tkinter window before OpenCV usage

    if mode == "Accuracy":
        image1_path = filedialog.askopenfilename(title="Select First Image")
        image2_path = filedialog.askopenfilename(title="Select Second Image")
        if not image1_path or not image2_path:
            messagebox.showerror("Error", "No image selected.")
            return
        img1 = cv2.imread(image1_path)
        img2 = cv2.imread(image2_path)
        if img1 is None or img2 is None:
            messagebox.showerror("Error", "Invalid image file selected.")
            return
        print(f"[INFO] Image 1 size: {img1.shape}, Image 2 size: {img2.shape}")
                # Apply stricter threshold for medical accuracy mode
        img1 = cv2.resize(img1, standard_size)
        img2 = cv2.resize(img2, standard_size)
        gray1 = cv2.cvtColor(img1, cv2.COLOR_BGR2GRAY)
        gray2 = cv2.cvtColor(img2, cv2.COLOR_BGR2GRAY)
        similarity, _ = ssim(gray1, gray2, full=True)
        difference_percentage = (1 - similarity) * 100

        if difference_percentage < 0.5:
            messagebox.showinfo("No Significant Difference", f"Similarity: {100 - difference_percentage:.4f}%No major fracture detected.")
        else:
            highlight_differences(img1, img2)

    elif mode == "Speed":
        try:
            threshold_value = float(threshold_var.get())
        except ValueError:
            messagebox.showerror("Error", "Please enter a valid number for threshold.")
            return

        imperfect_images.clear()

        file_paths = filedialog.askopenfilenames(title="Select Image(s)", filetypes=[("Image Files", "*.png *.jpg *.jpeg *.bmp *.tiff")])
        if not file_paths or perfect_image is None:
            messagebox.showerror("Error", "No image(s) or reference image selected.")
            return

        

        ref = cv2.resize(perfect_image, standard_size)

        for img_path in file_paths:
            if not os.path.exists(img_path):
                messagebox.showerror("Error", f"File not found: {img_path}")
                return
            img = cv2.imread(img_path)
            if img is None:
                messagebox.showerror("Error", f"Unable to read file: {img_path}")
                return
            img = cv2.resize(img, standard_size)
            similarity, _ = ssim(cv2.cvtColor(ref, cv2.COLOR_BGR2GRAY), cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), full=True)
            difference_percentage = (1 - similarity) * 100
            if difference_percentage > threshold_value:
                imperfect_images.append(img)
            root.update_idletasks()

        result_label.config(text=f"Imperfect Images: {len(imperfect_images)} Found")
        if imperfect_images:
            view_button.pack()
        try:
            threshold_value = float(threshold_var.get())
        except ValueError:
            messagebox.showerror("Error", "Please enter a valid number for threshold.")
            return

        
    elif mode == "Search":
        file_paths = filedialog.askopenfilenames(title="Select Image(s)", filetypes=[("Image Files", "*.png *.jpg *.jpeg *.bmp *.tiff")])
        if not file_paths or search_image is None:
            messagebox.showerror("Error", "No image(s) or search image selected.")
            return

        best_match = None
        best_similarity = -1
        best_image = None

        ref = cv2.resize(search_image, standard_size)

        for img_path in file_paths:
            if not os.path.exists(img_path):
                messagebox.showerror("Error", f"File not found: {img_path}")
                return
            img = cv2.imread(img_path)
            if img is None:
                messagebox.showerror("Error", f"Unable to read file: {img_path}")
                return
            img = cv2.resize(img, standard_size)
            similarity, _ = ssim(cv2.cvtColor(ref, cv2.COLOR_BGR2GRAY), cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), full=True)
            if similarity > best_similarity:
                best_similarity = similarity
                best_match = img_path
                best_image = img
            root.update_idletasks()

        if best_image is not None and best_similarity >= 0.2:
            result_label.config(text=f"Best Match Found: {os.path.basename(best_match)}")
            highlight_differences(search_image, best_image)
        else:
            messagebox.showinfo("No Match", "No image with at least 20% similarity found.")


def highlight_differences(img1, img2):
    def render_canvas(val=None):
        nonlocal threshold_value
        if val is not None:
            threshold_value = int(val)

        similarity, diff = ssim(gray1, gray2, full=True)
        diff_scaled = (1 - diff) * 255
        diff_scaled = np.uint8(diff_scaled)

        _, binary = cv2.threshold(diff_scaled, threshold_value, 255, cv2.THRESH_BINARY)
        contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        contour_view = img2.copy()
        cv2.drawContours(contour_view, contours, -1, (0, 0, 255), 2)

        heatmap_view = cv2.applyColorMap(diff_scaled, cv2.COLORMAP_JET)
        visual = heatmap_view if use_heatmap else contour_view

        canvas = np.ones((standard_size[1] + 80, standard_size[0] * 3 + 80 + 200, 3), dtype=np.uint8) * 255
        gap = 20
        x_offset, y_offset = 0, 0

        canvas[y_offset:y_offset+standard_size[1], x_offset:x_offset+standard_size[0]] = img1
        canvas[y_offset:y_offset+standard_size[1], standard_size[0] + gap + x_offset:standard_size[0]*2 + gap + x_offset] = img2
        canvas[y_offset:y_offset+standard_size[1], standard_size[0]*2 + gap*2 + x_offset:standard_size[0]*3 + gap*2 + x_offset] = visual

        if use_heatmap:
            legend = np.linspace(0, 255, 256).astype(np.uint8)
            legend = np.tile(legend[:, np.newaxis], (1, 30))
            legend_color = cv2.applyColorMap(legend, cv2.COLORMAP_JET)
            legend_block = np.ones((256, 200, 3), dtype=np.uint8) * 255
            legend_block[:256, :30] = legend_color
        
            cv2.putText(legend_block, 'More Difference', (40, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0,0,0), 1)
            cv2.putText(legend_block, 'Less Difference', (40, 250), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0,0,0), 1)
            canvas[10:266, -legend_block.shape[1]-10:-10] = legend_block

        difference_percentage = np.sum(diff_scaled >= threshold_value) / diff_scaled.size * 100
        cv2.putText(canvas, f"Difference: {difference_percentage:.2f}%", 
                    (canvas.shape[1]//2 - 100, canvas.shape[0] - 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,0,0), 2)
        cv2.putText(canvas, "Click to toggle view, 's' to save, ESC to close", 
                    (10, canvas.shape[0] - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (100, 100, 100), 1)

        cv2.imshow("Comparison Result", canvas)
        return canvas

    def toggle_mode(event, x, y, flags, param):
        nonlocal use_heatmap
        if event == cv2.EVENT_LBUTTONDOWN:
            use_heatmap = not use_heatmap
            render_canvas()

        

    def save_canvas():
        canvas = render_canvas()
        file_path = filedialog.asksaveasfilename(defaultextension=".png", filetypes=[("PNG Image", "*.png")])
        if file_path:
            cv2.imwrite(file_path, canvas)
            messagebox.showinfo("Saved", f"Image saved to {file_path}")

    img1 = cv2.resize(img1, standard_size)
    img2 = cv2.resize(img2, standard_size)
    gray1 = cv2.cvtColor(img1, cv2.COLOR_BGR2GRAY)
    gray2 = cv2.cvtColor(img2, cv2.COLOR_BGR2GRAY)

    threshold_value = 200
    use_heatmap = False

    cv2.namedWindow("Comparison Result", cv2.WINDOW_NORMAL)
    # Move Tkinter menu into OpenCV window frame using custom overlay
    
    cv2.resizeWindow("Comparison Result", 1500, 600)
    cv2.setMouseCallback("Comparison Result", toggle_mode)
    cv2.createTrackbar("Threshold", "Comparison Result", 200, 255, render_canvas)

    render_canvas()

    while True:
        key = cv2.waitKey(1) & 0xFF
        if key == ord('s'):
            save_canvas()
        elif key == 27 or cv2.getWindowProperty("Comparison Result", cv2.WND_PROP_VISIBLE) < 1:
            break
    cv2.destroyAllWindows()



def view_imperfect_images():
    if not imperfect_images:
        messagebox.showinfo("No Images", "No imperfect images to display.")
        return

    cols = 4
    rows = (len(imperfect_images) + cols - 1) // cols
    img_h, img_w = standard_size
    margin = 10

    grid_image = np.ones((rows * (img_h + margin), cols * (img_w + margin), 3), dtype=np.uint8) * 255

    file_paths = filedialog.askopenfilenames(title="Select Image(s)", filetypes=[("Image Files", "*.png *.jpg *.jpeg *.bmp *.tiff")])
    if not file_paths:
        return

    display_data = []
    ref = cv2.resize(perfect_image, standard_size)

    for img_path in file_paths:
        filename = os.path.basename(img_path)
        img = cv2.imread(img_path)
        if img is None:
            continue
        img = cv2.resize(img, standard_size)
        similarity, _ = ssim(cv2.cvtColor(ref, cv2.COLOR_BGR2GRAY), cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), full=True)
        diff_pct = (1 - similarity) * 100
        display_data.append((filename, img, diff_pct))

    display_data.sort(key=lambda x: x[2], reverse=True)

    for idx, (filename, img, diff_pct) in enumerate(display_data):
        resized = cv2.resize(img, standard_size)
        r = idx // cols
        c = idx % cols
        y = r * (img_h + margin)
        x = c * (img_w + margin)
        grid_image[y:y+img_h, x:x+img_w] = resized
        cv2.putText(grid_image, f"{filename[:20]}", (x+5, y+img_h-25), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0,0,0), 2)
        cv2.putText(grid_image, f"Diff: {diff_pct:.2f}%", (x+5, y+img_h-5), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0,0,0), 2)

    cv2.namedWindow("Imperfect Images", cv2.WINDOW_NORMAL)
    cv2.imshow("Imperfect Images", grid_image)
    cv2.waitKey(0)
    cv2.destroyAllWindows()

def select_perfect_image():
    global perfect_image
    img_path = filedialog.askopenfilename(title="Select Perfect Image")
    if img_path:
        perfect_image = cv2.imread(img_path)
        if perfect_image is not None:
            messagebox.showinfo("Success", "Perfect image selected successfully.")
        else:
            messagebox.showerror("Error", "Failed to load image.")

def select_search_image():
    global search_image
    img_path = filedialog.askopenfilename(title="Select Search Image")
    if img_path:
        search_image = cv2.imread(img_path)
        if search_image is not None:
            messagebox.showinfo("Success", "Search image selected successfully.")
        else:
            messagebox.showerror("Error", "Failed to load image.")




# GUI Setup
root = tk.Tk()
root.title("Image Comparison Tool")
root.geometry("500x420")


root.title("Image Comparison Tool")
root.geometry("500x420")

mode_var = StringVar(value="Accuracy")
threshold_var = StringVar(value="10")

Label(root, text="Select Mode:", font=("Arial", 12)).pack()
tk.Radiobutton(root, text="Accuracy Mode", variable=mode_var, value="Accuracy", command=select_mode).pack()
tk.Radiobutton(root, text="Speed Mode", variable=mode_var, value="Speed", command=select_mode).pack()
tk.Radiobutton(root, text="Search Mode", variable=mode_var, value="Search", command=select_mode).pack()

threshold_label = Label(root, text="Enter Acceptable Difference %:", font=("Arial", 10))
threshold_entry = Entry(root, textvariable=threshold_var, font=("Arial", 10))
select_perfect_button = Button(root, text="Select Perfect Image", command=select_perfect_image, font=("Arial", 10))
select_search_button = Button(root, text="Select Search Image", command=select_search_image, font=("Arial", 10))

Button(root, text="Start Comparison", command=compare_images, font=("Arial", 10)).pack(pady=10)
result_label = Label(root, text="Difference: Not calculated yet", font=("Arial", 12))
result_label.pack(pady=10)
view_button = Button(root, text="View Imperfect Images", font=("Arial", 10), command=view_imperfect_images)

root.mainloop()
