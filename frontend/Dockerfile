# PalletScan frontend: static React build served by nginx, /api proxied to the backend.
# Build context: frontend/.
FROM node:22-alpine AS build
WORKDIR /src
COPY package.json package-lock.json ./
RUN npm ci
COPY . .
# "/" makes the app call same-origin /api/... (nginx forwards it to the backend).
ENV VITE_API_URL=/
RUN npm run build

FROM nginx:1.27-alpine
COPY nginx.conf /etc/nginx/conf.d/default.conf
COPY --from=build /src/dist /usr/share/nginx/html
EXPOSE 80
