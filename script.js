
document.addEventListener("DOMContentLoaded", function () {

    /* =====================================================
       SEARCH ENGINE
    ===================================================== */

    const searchInput = document.getElementById("searchInput");
    const searchResults = document.getElementById("searchResults");
    const searchBtn = document.getElementById("searchBtn");

    if (searchInput && searchResults && searchBtn) {

        const searchItems = searchResults.querySelectorAll(".search-item");

        // Show matching search results
        searchInput.addEventListener("input", function () {

            const query = searchInput.value.toLowerCase().trim();
            let found = false;

            searchItems.forEach(function (item) {

                const text = item.textContent.toLowerCase();

                if (query !== "" && text.includes(query)) {
                    item.style.display = "flex";
                    found = true;
                } else {
                    item.style.display = "none";
                }

            });

            if (query.length > 0 && found) {
                searchResults.classList.remove("hidden");
            } else {
                searchResults.classList.add("hidden");
            }

        });

        // Search result click
        searchItems.forEach(function (item) {

            item.addEventListener("click", function () {

                const target = this.getAttribute("data-target");
                const targetElement = document.getElementById(target);

                searchInput.value = this.textContent.trim();
                searchResults.classList.add("hidden");

                if (targetElement) {
                    targetElement.scrollIntoView({
                        behavior: "smooth",
                        block: "center"
                    });
                }

            });

        });

        // Search button
        searchBtn.addEventListener("click", function () {

            const query = searchInput.value.trim().toLowerCase();

            if (query === "") {
                alert("Please enter a health condition.");
                searchInput.focus();
                return;
            }

            const conditions = [
                "heart",
                "cardiac",
                "brain stroke",
                "stroke",
                "liver",
                "diabetes",
                "sugar"
            ];

            const matched = conditions.some(function (condition) {
                return query.includes(condition);
            });

            if (matched) {

                const assessmentSection = document.getElementById("assessment");

                if (assessmentSection) {
                    assessmentSection.scrollIntoView({
                        behavior: "smooth"
                    });
                }

                searchResults.classList.add("hidden");

            } else {

                alert(
                    "No matching health module found. Try Heart Disease, Brain Stroke, Liver Disease or Diabetes."
                );

            }

        });

        // Hide search results when clicking outside
        document.addEventListener("click", function (event) {

            if (!event.target.closest(".search-container")) {
                searchResults.classList.add("hidden");
            }

        });

    }


    /* =====================================================
       INDIVIDUAL DISEASE ASSESSMENT BUTTONS
    ===================================================== */

    const assessmentButtons = document.querySelectorAll(".assessment-btn");

    assessmentButtons.forEach(function (button) {

        button.addEventListener("click", function () {

            const card = this.closest(".assessment-card");

            if (!card) return;

            const heading = card.querySelector("h3");

            if (!heading) return;

            const disease = heading.textContent.trim();

            const assessmentPages = {
                "Heart Disease": "heart.html",
                "Brain Stroke": "stroke.html",
                "Liver Disease": "liver.html",
                "Diabetes": "diabetes.html"
            };

            const page = assessmentPages[disease];

            if (page) {
                window.location.href = page;
            } else {
                alert("Assessment page not configured for " + disease + ".");
            }

        });

    });


    /* =====================================================
       SMART HEALTH ASSISTANT CHATBOT
    ===================================================== */

    const openChatbot = document.getElementById("openChatbot");
    const chatbotWindow = document.getElementById("chatbotWindow");
    const closeChatbot = document.getElementById("closeChatbot");

    const chatbotForm = document.getElementById("chatbotForm");
    const chatbotInput = document.getElementById("chatbotInput");
    const chatbotMessages = document.getElementById("chatbotMessages");

    // Open chatbot
    if (openChatbot && chatbotWindow) {

        openChatbot.addEventListener("click", function () {

            chatbotWindow.classList.remove("hidden");
            chatbotWindow.setAttribute("aria-hidden", "false");

            if (chatbotInput) {
                chatbotInput.focus();
            }

        });

    }

    // Close chatbot
    if (closeChatbot && chatbotWindow) {

        closeChatbot.addEventListener("click", function () {

            chatbotWindow.classList.add("hidden");
            chatbotWindow.setAttribute("aria-hidden", "true");

        });

    }

    // Add messages to chatbot
    function addChatMessage(message, sender) {

        if (!chatbotMessages) return;

        const messageElement = document.createElement("div");

        messageElement.classList.add("chatbot-message", sender);
        messageElement.textContent = message;

        chatbotMessages.appendChild(messageElement);

        chatbotMessages.scrollTop = chatbotMessages.scrollHeight;

    }

    // Health assistant responses
    function getHealthResponse(message) {

        const query = message.toLowerCase();

        if (
            query.includes("hello") ||
            query.includes("hi") ||
            query.includes("hey")
        ) {
            return "Hello! Welcome to MediCare. How can I help you with general health information today?";
        }

        if (query.includes("heart") || query.includes("cardiac")) {
            return "Heart health is important. Regular physical activity, a balanced diet and routine medical check-ups can support heart health. If you experience chest pain or difficulty breathing, seek emergency medical care.";
        }

        if (query.includes("stroke") || query.includes("brain")) {
            return "Sudden face drooping, arm weakness or speech difficulty can be signs of a stroke. Seek emergency medical help immediately if these symptoms occur.";
        }

        if (query.includes("liver")) {
            return "To support liver health, maintain a balanced diet, exercise regularly and avoid excessive alcohol. Consult a healthcare professional if you notice persistent symptoms.";
        }

        if (query.includes("diabetes") || query.includes("sugar")) {
            return "Diabetes management may involve blood glucose monitoring, a balanced diet, physical activity and medical guidance. A healthcare professional can advise you about testing and treatment.";
        }

        if (
            query.includes("fever") ||
            query.includes("cold") ||
            query.includes("cough")
        ) {
            return "Rest, drink enough fluids and monitor your symptoms. If symptoms are severe, persistent or getting worse, consult a healthcare professional.";
        }

        if (query.includes("diet") || query.includes("food")) {
            return "A balanced diet generally includes fruits, vegetables, whole grains, protein and adequate water. Your individual nutritional needs may vary.";
        }

        if (query.includes("exercise") || query.includes("fitness")) {
            return "Regular physical activity can improve overall health. Choose activities suitable for your fitness level and consult a healthcare professional if you have medical concerns.";
        }

        if (query.includes("appointment") || query.includes("doctor")) {
            return "If you are concerned about your health, consider booking an appointment with a qualified healthcare professional for personal advice.";
        }

        return "I can help with general information about heart health, brain stroke, liver health, diabetes, diet and fitness. I provide general information, not a medical diagnosis.";
    }


    /* =====================================================
       CHATBOT FORM SUBMISSION
    ===================================================== */

    if (chatbotForm && chatbotInput && chatbotMessages) {

        chatbotForm.addEventListener("submit", function (event) {

            event.preventDefault();

            const userMessage = chatbotInput.value.trim();

            if (userMessage === "") return;

            // Show user's message
            addChatMessage(userMessage, "user");

            chatbotInput.value = "";

            // Generate assistant response
            setTimeout(function () {

                const response = getHealthResponse(userMessage);

                addChatMessage(response, "bot");

            }, 500);

        });

    }


    /* =====================================================
       CHATBOT QUICK SUGGESTIONS
    ===================================================== */

    const chatSuggestions = document.querySelectorAll(".chat-suggestion");

    chatSuggestions.forEach(function (suggestion) {

        suggestion.addEventListener("click", function () {

            if (!chatbotInput || !chatbotForm) return;

            chatbotInput.value = this.textContent.trim();

            chatbotForm.dispatchEvent(
                new Event("submit", {
                    bubbles: true,
                    cancelable: true
                })
            );

        });

    });


    /* =====================================================
       CLOSE CHATBOT WHEN CLICKING OUTSIDE
    ===================================================== */

    document.addEventListener("click", function (event) {

        if (
            chatbotWindow &&
            openChatbot &&
            !chatbotWindow.classList.contains("hidden") &&
            !chatbotWindow.contains(event.target) &&
            !openChatbot.contains(event.target)
        ) {
            chatbotWindow.classList.add("hidden");
            chatbotWindow.setAttribute("aria-hidden", "true");
        }

    });


    /* =====================================================
       CONTACT FORM
    ===================================================== */

    const contactForm = document.getElementById("contactForm");

    if (contactForm) {

        contactForm.addEventListener("submit", function (event) {

            event.preventDefault();

            alert(
                "Thank you! Your message has been received by the MediCare team."
            );

            contactForm.reset();

        });

    }


    /* =====================================================
       ACTIVE NAVIGATION
    ===================================================== */

    const sections = document.querySelectorAll("section[id]");
    const navLinks = document.querySelectorAll("nav ul li a");

    function updateActiveLink() {

        let current = "home";

        sections.forEach(function (section) {

            const sectionTop = section.offsetTop - 160;

            if (window.scrollY >= sectionTop) {
                current = section.getAttribute("id");
            }

        });

        navLinks.forEach(function (link) {

            const href = link.getAttribute("href");

            link.classList.toggle(
                "active",
                href === "#" + current
            );

        });

    }

    window.addEventListener("scroll", updateActiveLink);

    updateActiveLink();

});
